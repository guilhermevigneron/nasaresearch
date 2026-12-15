"""Sub-Pixel, NaN-Aware 4-Epoch Photometry & Astrometry Refinement for All 17 Roman Dataset K KBOs.

Eliminates the integer-pixel smearing, [2:-2] peak clipping, and zero-fill masking biases
identified in the GPU shift-and-stack photometry audit:
1. For each of the 10 detectors hosting the 17 visually verified KBOs, loads 24 F106 + 24 F158
   exposures, masks 0x03 (DO_NOT_USE | SATURATED) DQ pixels and static stars (>4 sigma, 9x9 dilated)
   with NaN (never 0.0).
2. Projects each KBO's exact sub-pixel position (x_k, y_k) via each frame's own gwcs.invert()
   and resamples a 21x21 cutout centered at (10.0, 10.0) using NaN-aware bilinear interpolation.
3. Combines frames using NaN-aware 3-sigma-clipped mean (preserving PSF peak flux while rejecting
   cosmic rays) on:
   - Full 24-frame F106 and F158 stacks -> calibrated total AB magnitudes & (F106 - F158) colors
   - Four independent 12-frame sub-stacks (F106 H1, F106 H2, F158 H1, F158 H2) with 5x5 sub-pixel
     centroids -> 4 calibrated MPC ADES epochs per KBO (excluding duplicate RGPU11 = ROMK03).
"""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import roman_datamodels as rdm
from astropy.stats import sigma_clipped_stats
from astropy.time import Time
from scipy.ndimage import binary_dilation, map_coordinates

from track_a_gpu_survey_all18 import APCORR_F106, APCORR_F158, download_to_dir, select_stack_obs_ids


def nan_bilinear_cutout(img: np.ndarray, xc: float, yc: float, half: int = 10) -> np.ndarray:
    """Resample a (2*half+1)x(2*half+1) cutout centered at exact sub-pixel (xc, yc) preserving NaNs."""
    grid = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(yc + grid, xc + grid, indexing="ij")
    valid = np.isfinite(img).astype(np.float64)
    filled = np.where(np.isfinite(img), img, 0.0)
    num = map_coordinates(filled, [yy, xx], order=1, mode="constant", cval=0.0)
    den = map_coordinates(valid, [yy, xx], order=1, mode="constant", cval=0.0)
    out = np.full_like(num, np.nan)
    ok = den > 0.85
    out[ok] = num[ok] / den[ok]
    return out


def nan_sigma_clipped_mean(cube: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Pixel-wise NaN-aware sigma-clipped mean across axis 0 (rejects cosmic rays without clipping PSF peaks)."""
    med = np.nanmedian(cube, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(cube - med[None, :, :]), axis=0)
    mad = np.where(np.isfinite(mad) & (mad > 0), mad, 1e9)
    keep = np.isfinite(cube) & (np.abs(cube - med[None, :, :]) <= sigma * mad[None, :, :])
    cnt = np.sum(keep, axis=0)
    tot = np.sum(np.where(keep, cube, 0.0), axis=0)
    out = np.full(cube.shape[1:], np.nan, dtype=np.float64)
    ok = cnt >= 3
    out[ok] = tot[ok] / cnt[ok]
    return out


def measure_cutout_centroid_and_ab(
    stack_2d: np.ndarray,
    conv_mjysr: float,
    pixel_area_sr: float,
    apcorr_mag: float,
    half: int = 10,
) -> dict:
    """Measure 5x5 sub-pixel centroid offset (dx, dy) from center and total aperture-corrected AB mag."""
    # Local residual background in annulus r in [6, 9.5]
    yy, xx = np.mgrid[: 2 * half + 1, : 2 * half + 1]
    rr0 = np.hypot(xx - half, yy - half)
    bg_vals = stack_2d[(rr0 >= 6.0) & (rr0 <= 9.5)]
    bg_vals = bg_vals[np.isfinite(bg_vals)]
    bg = float(np.median(bg_vals)) if len(bg_vals) >= 10 else 0.0
    bg_rms = 1.4826 * float(np.median(np.abs(bg_vals - bg))) if len(bg_vals) >= 10 else np.nan
    clean = stack_2d - bg

    # Search peak within +/- 2 px of center, then 5x5 positive-weighted sub-pixel centroid
    inner = clean[half - 2 : half + 3, half - 2 : half + 3]
    if not np.any(np.isfinite(inner)):
        return {"dx": 0.0, "dy": 0.0, "ab_mag": None, "rms_mag": None, "snr": 0.0}
    py, px = np.unravel_index(np.nanargmax(inner), inner.shape)
    cy, cx = half - 2 + int(py), half - 2 + int(px)
    sub = clean[cy - 2 : cy + 3, cx - 2 : cx + 3]
    w = np.where(np.isfinite(sub), np.clip(sub, 0.0, None), 0.0)
    w_sum = float(np.sum(w))
    if w_sum > 0:
        yy5, xx5 = np.mgrid[cy - 2 : cy + 3, cx - 2 : cx + 3]
        xc = float(np.sum(xx5 * w) / w_sum)
        yc = float(np.sum(yy5 * w) / w_sum)
    else:
        xc, yc = float(cx), float(cy)

    rr = np.hypot(xx - xc, yy - yc)
    ap_vals = clean[rr <= 2.5]
    n_ap = int(np.isfinite(ap_vals).sum())
    ap_dns = float(np.nansum(ap_vals))
    ap_err = bg_rms * np.sqrt(max(1, n_ap) * (1.0 + max(1, n_ap) / max(1, len(bg_vals)))) if np.isfinite(bg_rms) else np.nan
    snr = float(ap_dns / ap_err) if (np.isfinite(ap_err) and ap_err > 0) else 0.0
    flux_jy = ap_dns * conv_mjysr * 1e6 * pixel_area_sr
    ab_mag = round(float(-2.5 * np.log10(flux_jy / 3631.0)) + apcorr_mag, 2) if flux_jy > 0 else None
    rms_mag = round(float(np.hypot(0.04, 1.0857 / max(snr, 1.0))), 2) if (ab_mag is not None and snr > 0) else None
    return {
        "dx": xc - half,
        "dy": yc - half,
        "ab_mag": ab_mag,
        "rms_mag": rms_mag,
        "snr": round(snr, 2),
    }


def load_clean_frames(paths: list[Path]) -> list[dict]:
    frames = []
    for p in paths:
        dm = rdm.open(p)
        data = np.asarray(dm.data, dtype=np.float32)
        dq = np.asarray(dm.dq, dtype=np.uint32)
        bad = ((dq & 0x03) != 0) | ~np.isfinite(data)
        _, med, std = sigma_clipped_stats(data[~bad], sigma=3.0, maxiters=3)
        sub = data - np.float32(med)
        sub[bad] = np.nan
        t_start = Time(dm.meta.exposure.start_time).utc
        t_end = Time(dm.meta.exposure.end_time).utc
        t_mid = Time(0.5 * (t_start.mjd + t_end.mjd), format="mjd", scale="utc")
        eph = dm.meta.ephemeris
        phot = dm.meta.photometry
        frames.append({
            "data": sub,
            "wcs": dm.meta.wcs,
            "t_mid": t_mid,
            "rms": float(std),
            "conv_mjysr": float(phot.conversion_megajanskys),
            "pixel_area_sr": float(phot.pixel_area),
            "bcrs_km": np.array([float(eph.spatial_x), float(eph.spatial_y), float(eph.spatial_z)], dtype=np.float64),
        })
    return frames


def mask_static_stars_local(frames: list[dict], ra_ref: float, dec_ref: float, vx: float, vy: float, t_ref_mjd: float) -> list[np.ndarray]:
    """For a given KBO trajectory, compute local static-sky median around the path and subtract it, masking static stars with NaN."""
    cosd = float(np.cos(np.deg2rad(dec_ref)))
    # Build sky-aligned cutouts at the midpoint of the KBO's track to identify static stars along its path
    # Simpler & exact: for each frame k, subtract median of all OTHER frames > 1.0 hr away at that exact sky pixel!
    # Even faster: sample each frame k's 21x21 cutout at (ra_k, dec_k), AND also sample the static sky at (ra_k, dec_k)
    # from frames separated by >= 1.2 hr (where the KBO has moved >= 0.9" = 8 px away!).
    n = len(frames)
    mjds = np.array([f["t_mid"].mjd for f in frames])
    cutouts = []
    for k, fr in enumerate(frames):
        dt_hr = (fr["t_mid"].mjd - t_ref_mjd) * 24.0
        ra_k = ra_ref + (vx * dt_hr) / (3600.0 * cosd)
        dec_k = dec_ref + (vy * dt_hr) / 3600.0
        xk, yk = fr["wcs"].invert(ra_k, dec_k)
        c_k = nan_bilinear_cutout(fr["data"], float(xk), float(yk), half=10)

        # Build static sky at exact sky coord (ra_k, dec_k) from frames >= 1.2 hr away
        far_idx = np.where(np.abs(mjds - mjds[k]) * 24.0 >= 1.2)[0]
        if len(far_idx) >= 5:
            # Sample up to 9 far frames for a clean static-sky median at (ra_k, dec_k)
            pick = far_idx[np.linspace(0, len(far_idx) - 1, min(9, len(far_idx))).astype(int)]
            sky_stack = []
            for j in pick:
                xj, yj = frames[j]["wcs"].invert(ra_k, dec_k)
                sky_stack.append(nan_bilinear_cutout(frames[j]["data"], float(xj), float(yj), half=10))
            sky_med = np.nanmedian(np.stack(sky_stack, axis=0), axis=0)
            star_m = (sky_med > 4.0 * fr["rms"]) | ~np.isfinite(sky_med)
            star_m = binary_dilation(star_m, iterations=2)
            c_sub = c_k - sky_med
            c_sub[star_m] = np.nan
        else:
            c_sub = c_k
        cutouts.append(c_sub)
    return cutouts


def main() -> None:
    t0_all = time.time()
    survey = json.loads(Path("reports/track_a_gpu_survey_all18.json").read_text())
    kbos = [
        c for _, info in sorted(survey["detectors"].items())
        for c in info["candidates"]
        if c.get("f106_confirmed") and float(c.get("dual_vx_arcsec_hr", 0.0)) < -0.2
    ]
    print(f"Refining sub-pixel NaN-safe photometry & 4-epoch ADES for {len(kbos)} KBOs...", flush=True)

    df = pd.read_parquet("data/roman_pid1083_obs.parquet")
    df["det"] = df["obs_id"].astype(str).str.extract(r"_(wfi\d\d)_")

    # Group KBOs by detector (only 10 detectors!)
    by_det: dict[str, list[tuple[int, dict]]] = {}
    for idx, c in enumerate(kbos, 1):
        by_det.setdefault(c["detector"], []).append((idx, c))

    refined = []
    ades_rows = []
    for det, items in sorted(by_det.items()):
        print(f"\n=== Sub-pixel refinement: {det} ({len(items)} KBOs) ===", flush=True)
        sub158 = df[(df["det"] == det) & (df["filters"] == "F158")]
        ra0_med, dec0_med = float(sub158["s_ra"].median()), float(sub158["s_dec"].median())
        tmp_dir = Path("data/roman_gpu_tmp_subpx") / det

        f106_oids = select_stack_obs_ids(df, det, "F106", ra0_med, dec0_med, n_frames=24)
        f158_oids = select_stack_obs_ids(df, det, "F158", ra0_med, dec0_med, n_frames=24)
        with ThreadPoolExecutor(max_workers=6) as ex:
            f106_paths = list(ex.map(lambda oid: download_to_dir(oid, tmp_dir / "f106"), f106_oids))
            f158_paths = list(ex.map(lambda oid: download_to_dir(oid, tmp_dir / "f158"), f158_oids))

        fr106 = load_clean_frames(f106_paths)
        fr158 = load_clean_frames(f158_paths)
        t_f106_0 = fr106[0]["t_mid"].mjd
        t_f158_0 = fr158[0]["t_mid"].mjd
        conv106, pix106 = fr106[0]["conv_mjysr"], fr106[0]["pixel_area_sr"]
        conv158, pix158 = fr158[0]["conv_mjysr"], fr158[0]["pixel_area_sr"]

        for kbo_idx, c in items:
            trk_sub = f"RGPU{kbo_idx:02d}"
            vx, vy = float(c["dual_vx_arcsec_hr"]), float(c["dual_vy_arcsec_hr"])
            cosd = float(np.cos(np.deg2rad(c["f158_dec_t0"])))

            # Sub-pixel NaN-aware cutout stacks in F106 and F158
            cuts106 = np.stack(mask_static_stars_local(fr106, c["f106_ra_t0"], c["f106_dec_t0"], vx, vy, t_f106_0), axis=0)
            cuts158 = np.stack(mask_static_stars_local(fr158, c["f158_ra_t0"], c["f158_dec_t0"], vx, vy, t_f158_0), axis=0)

            full106 = nan_sigma_clipped_mean(cuts106, sigma=3.0)
            full158 = nan_sigma_clipped_mean(cuts158, sigma=3.0)
            m106 = measure_cutout_centroid_and_ab(full106, conv106, pix106, APCORR_F106)
            m158 = measure_cutout_centroid_and_ab(full158, conv158, pix158, APCORR_F158)
            yh = round(m106["ab_mag"] - m158["ab_mag"], 2) if (m106["ab_mag"] is not None and m158["ab_mag"] is not None) else None

            # 4 independent 12-frame sub-stack epochs for MPC ADES (F106 H1, F106 H2, F158 H1, F158 H2)
            sub_epochs = []
            for filt, band, frames_f, cuts_f, ra_ref, dec_ref, t_ref, conv_f, pix_f, apc_f in [
                ("F106", "Y", fr106, cuts106, c["f106_ra_t0"], c["f106_dec_t0"], t_f106_0, conv106, pix106, APCORR_F106),
                ("F158", "H", fr158, cuts158, c["f158_ra_t0"], c["f158_dec_t0"], t_f158_0, conv158, pix158, APCORR_F158),
            ]:
                for half_i, sl in enumerate((slice(0, 12), slice(12, 24)), 1):
                    sub_s = nan_sigma_clipped_mean(cuts_f[sl], sigma=3.0)
                    ms = measure_cutout_centroid_and_ab(sub_s, conv_f, pix_f, apc_f)
                    sub_fr = frames_f[sl]
                    # Midpoint frame of the 12-frame sub-stack
                    mid_fr = sub_fr[len(sub_fr) // 2]
                    t_sub_mjd = float(np.mean([f["t_mid"].mjd for f in sub_fr]))
                    t_sub = Time(t_sub_mjd, format="mjd", scale="utc")
                    bcrs_sub = np.mean([f["bcrs_km"] for f in sub_fr], axis=0)
                    dt_hr = (t_sub_mjd - t_ref) * 24.0
                    ra_pred = ra_ref + (vx * dt_hr) / (3600.0 * cosd)
                    dec_pred = dec_ref + (vy * dt_hr) / 3600.0
                    x_pred, y_pred = mid_fr["wcs"].invert(ra_pred, dec_pred)
                    ra_meas, dec_meas = mid_fr["wcs"](float(x_pred) + ms["dx"], float(y_pred) + ms["dy"])
                    rms_pos = round(float(np.hypot(0.025, 0.22 / (2.35 * max(ms["snr"], 1.0)))), 3)
                    sub_epochs.append({
                        "filt": filt, "band": band, "half": half_i,
                        "iso": t_sub.isot + "Z", "mjd": t_sub_mjd,
                        "ra": round(float(ra_meas), 6), "dec": round(float(dec_meas), 6),
                        "rms_pos": rms_pos, "ab_mag": ms["ab_mag"], "rms_mag": ms["rms_mag"], "snr": ms["snr"],
                        "bcrs_km": bcrs_sub.tolist(),
                    })

            # Exact sub-pixel velocity from 4 sub-stack epochs (spanning ~7.8 hr between H1_F106 and H2_F158!)
            ts = np.array([(e["mjd"] - sub_epochs[0]["mjd"]) * 24.0 for e in sub_epochs])
            ras = np.array([e["ra"] for e in sub_epochs])
            decs = np.array([e["dec"] for e in sub_epochs])
            p_ra = np.polyfit(ts, (ras - ras[0]) * cosd * 3600.0, 1)
            p_dec = np.polyfit(ts, (decs - decs[0]) * 3600.0, 1)
            res = np.hypot((ras - ras[0]) * cosd * 3600.0 - np.polyval(p_ra, ts), (decs - decs[0]) * 3600.0 - np.polyval(p_dec, ts))
            rms_4ep_mas = round(float(np.sqrt(np.mean(res**2)) * 1000.0), 1)
            span_4ep_hr = round(float(ts[-1] - ts[0]), 2)

            rec = {
                "id": c["id"],
                "trkSub": trk_sub,
                "is_duplicate_of_ROMK03": c["id"] == "GPU-wfi12-01",
                "detector": det,
                "f106_subpx_ab": m106["ab_mag"],
                "f106_subpx_err": m106["rms_mag"],
                "f106_subpx_snr": m106["snr"],
                "f158_subpx_ab": m158["ab_mag"],
                "f158_subpx_err": m158["rms_mag"],
                "f158_subpx_snr": m158["snr"],
                "color_F106_minus_F158_subpx": yh,
                "vx_4ep_arcsec_hr": round(float(p_ra[0]), 4),
                "vy_4ep_arcsec_hr": round(float(p_dec[0]), 4),
                "span_4ep_hr": span_4ep_hr,
                "rms_4ep_mas": rms_4ep_mas,
                "sub_epochs": sub_epochs,
            }
            refined.append(rec)
            print(
                f"  {c['id']:13} ({trk_sub}) | F106={m106['ab_mag']} ({m106['snr']:5.1f}s) | "
                f"F158={m158['ab_mag']} ({m158['snr']:5.1f}s) | Y-H={yh} | "
                f"{span_4ep_hr:.2f}h v=({p_ra[0]:+.4f}, {p_dec[0]:+.4f})\"/hr | 4-ep RMS={rms_4ep_mas:5.1f} mas",
                flush=True,
            )

            # Export 4-epoch ADES rows for the 16 NEW KBOs (exclude RGPU11 = duplicate of 12-epoch ROMK03)
            if not rec["is_duplicate_of_ROMK03"]:
                for e in sub_epochs:
                    if e["ab_mag"] is None:
                        continue
                    p1, p2, p3 = e["bcrs_km"]
                    ades_rows.append(
                        f"||{trk_sub}|CCD|274|{e['iso']}|{e['ra']:.6f}|{e['dec']:.6f}|"
                        f"{e['rms_pos']:.3f}|{e['rms_pos']:.3f}|Gaia3|"
                        f"{e['ab_mag']:.2f}|{e['rms_mag']:.2f}|{e['band']}|ICRF_KM|0|{p1}|{p2}|{p3}"
                    )

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Save refined JSON & 4-epoch ADES PSV (16 unique new KBOs -> 64 rows!)
    Path("reports/track_a_gpu17_subpixel_refined.json").write_text(json.dumps({
        "n_kbos_refined": len(refined),
        "n_unique_new_kbos_in_ades": sum(1 for r in refined if not r["is_duplicate_of_ROMK03"]),
        "n_ades_rows": len(ades_rows),
        "wall_sec": round(time.time() - t0_all, 1),
        "kbos": refined,
    }, indent=2))

    header = [
        "# version=2017",
        "# observatory",
        "! mpcCode 274",
        "! name Nancy Grace Roman Space Telescope (draft — replace with official MPC code)",
        "# submitter",
        "! name G. Vigneron",
        "# observers",
        "! name Roman Commissioning Team (MAST PID 1083)",
        "# measurers",
        "! name G. Vigneron",
        "# telescope",
        "! design Reflector",
        "! aperture 2.36",
        "! detector HgCdTe",
        "permID|provID|trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat|mag|rmsMag|band|sys|ctr|pos1|pos2|pos3",
    ]
    Path("reports/Roman_DatasetK_GPU17_KBO_ADES.psv").write_text("\n".join(header + ades_rows) + "\n")
    print(f"\nSaved sub-pixel refined catalog & {len(ades_rows)}-row 4-epoch ADES (16 unique KBOs; RGPU11=ROMK03 excluded)!", flush=True)


if __name__ == "__main__":
    main()

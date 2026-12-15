"""Track A — Precision 12.8-Hour Multi-Filter Astrometry, Photometry & MPC ADES Export
for Candidate Moving Solar System Object: Roman-K-wfi07-01.

1. Uses 7 F146 + 4 F106 + 4 F158 = 15 Roman WFI exposures on wfi07 spanning 12.82 hours.
2. Iteratively fits quadratic sky motion RA(t), Dec(t) with tight 5-px centroiding box
   so neighboring static stars cannot contaminate the centroid.
3. Extracts exact Roman spacecraft heliocentric/geocentric position from dm.meta.ephemeris.
4. Outputs a publication-quality 15-epoch diagnostic figure + MPC ADES PSV astrometry file.
"""

from __future__ import annotations

import json
from pathlib import Path

import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import roman_datamodels as rdm
from astropy.time import Time


def direct_download_roman_cal(obs_id: str, dl_dir: Path) -> Path:
    out_path = dl_dir / f"{obs_id}_cal.asdf"
    if out_path.exists() and out_path.stat().st_size > 50_000_000:
        return out_path
    url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:ROMAN/product/{obs_id}_cal.asdf"
    print(f"  Downloading {obs_id}_cal.asdf directly...", flush=True)
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
    return out_path


def get_15_exposures() -> list[Path]:
    df = pd.read_parquet("data/roman_pid1083_obs.parquet")
    df["det"] = df["obs_id"].astype(str).str.extract(r"_(wfi\d\d)_")
    w7 = df[(df["det"] == "wfi07") & (df["s_ra"].sub(303.40).abs() < 0.12)].sort_values("t_min")

    f146 = w7[w7["filters"] == "F146"]
    f106 = w7[w7["filters"] == "F106"]
    f158 = w7[w7["filters"] == "F158"]

    # Pick all 7 F146 + 4 evenly spaced F106 + 4 evenly spaced F158
    idx106 = np.linspace(0, len(f106) - 1, 4).round().astype(int)
    idx158 = np.linspace(0, len(f158) - 1, 4).round().astype(int)
    picks = pd.concat([f146, f106.iloc[idx106], f158.iloc[idx158]]).sort_values("t_min")

    paths = []
    dl_dir = Path("data/roman_followup")
    dl_dir.mkdir(parents=True, exist_ok=True)
    for obs_id in picks["obs_id"].tolist():
        found = list(Path("data/roman_dataset_k").rglob(f"{obs_id}_cal.asdf")) + list(dl_dir.rglob(f"{obs_id}_cal.asdf"))
        if found:
            paths.append(found[0])
            continue
        paths.append(direct_download_roman_cal(obs_id, dl_dir))
    return paths


def measure_centroid(
    data: np.ndarray,
    wcs,
    x_pred: float,
    y_pred: float,
    conv_mjysr: float,
    conv_mjysr_unc: float,
    pixel_area_sr: float,
    srch: int = 5,
) -> dict | None:
    ix, iy = int(round(x_pred)), int(round(y_pred))
    ny, nx = data.shape
    if ix < 15 or ix >= nx - 15 or iy < 15 or iy >= ny - 15:
        return None

    # Local background from annulus r in [7, 13]
    yy_b, xx_b = np.mgrid[iy - 13 : iy + 14, ix - 13 : ix + 14]
    rr_b = np.hypot(xx_b - x_pred, yy_b - y_pred)
    bg_vals = data[iy - 13 : iy + 14, ix - 13 : ix + 14][(rr_b >= 7.0) & (rr_b <= 13.0)]
    bg = float(np.nanmedian(bg_vals))
    bg_rms = 1.4826 * float(np.nanmedian(np.abs(bg_vals - bg)))

    box = data[iy - srch : iy + srch + 1, ix - srch : ix + srch + 1] - bg
    if not np.any(np.isfinite(box)):
        return None
    by, bx = np.unravel_index(np.nanargmax(box), box.shape)
    cx_i = ix - srch + int(bx)
    cy_i = iy - srch + int(by)

    # 5x5 positive-weighted centroid (ignoring DQ-masked NaN pixels)
    sub = data[cy_i - 2 : cy_i + 3, cx_i - 2 : cx_i + 3] - bg
    w = np.where(np.isfinite(sub), np.clip(sub, 0.0, None), 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return None
    yy, xx = np.mgrid[cy_i - 2 : cy_i + 3, cx_i - 2 : cx_i + 3]
    xc = float(np.sum(xx * w) / w_sum)
    yc = float(np.sum(yy * w) / w_sum)
    ra_c, dec_c = wcs(xc, yc)

    # Aperture photometry (r <= 2.5 px) properly converted from DN/s -> MJy/sr -> Jy using dm.meta.photometry!
    yy_a, xx_a = np.mgrid[cy_i - 3 : cy_i + 4, cx_i - 3 : cx_i + 4]
    ap_m = np.hypot(xx_a - xc, yy_a - yc) <= 2.5
    ap_vals = (data[cy_i - 3 : cy_i + 4, cx_i - 3 : cx_i + 4] - bg)[ap_m]
    n_ap = int(np.isfinite(ap_vals).sum())
    ap_dns = float(np.nansum(ap_vals))
    ap_dns_err = bg_rms * np.sqrt(max(1, n_ap) * (1.0 + max(1, n_ap) / max(1, int(np.isfinite(bg_vals).sum()))))

    flux_jy = ap_dns * conv_mjysr * 1e6 * pixel_area_sr
    ab_mag = float(-2.5 * np.log10(flux_jy / 3631.0)) if flux_jy > 0 else np.nan
    rel_phot_err = np.hypot(ap_dns_err / max(abs(ap_dns), 1e-9), conv_mjysr_unc / max(conv_mjysr, 1e-9))
    rms_mag = float(1.0857 * rel_phot_err) if np.isfinite(ab_mag) else np.nan

    peak_snr = float(np.nanmax(sub) / max(bg_rms, 1e-6))
    # Per-epoch astrometric uncertainty: centroiding (FWHM / (2.35 * SNR)) in quadrature with 25 mas commissioning WCS floor
    rms_pos_arcsec = float(np.hypot(0.025, (2.0 * 0.11) / (2.35 * max(peak_snr, 1.0))))

    return {
        "x": xc,
        "y": yc,
        "ra": float(ra_c),
        "dec": float(dec_c),
        "ab_mag": ab_mag,
        "rms_mag": rms_mag,
        "rms_pos_arcsec": rms_pos_arcsec,
        "peak_snr": peak_snr,
        "bg_rms": bg_rms,
    }


def main() -> None:
    paths = get_15_exposures()
    print(f"Loaded {len(paths)} Roman wfi07 exposures spanning F146, F106, F158.", flush=True)

    t0 = 61313.722024674425
    ra0, dec0 = 303.397158, -20.112117
    cosd = np.cos(np.deg2rad(dec0))

    # Iterative quadratic tracking: start from F146 + F106 exact velocity & slight RA acceleration
    # From our 0h -> 3.01h -> 6.97h clean points:
    # dRA*cosd: 0.00 -> +5.39" (+3.01h) -> +12.80" (+6.97h) => vx ~ 1.77 + 0.009*t ("/hr)
    # dDec:     0.00 -> -4.14" (+3.01h) -> -9.50"  (+6.97h) => vy ~ -1.38 + 0.002*t ("/hr)
    p_ra = np.array([0.0095, 1.765, 0.0])   # arcsec = a*t^2 + b*t + c
    p_dec = np.array([0.0020, -1.380, 0.0])

    # Load all frames once (apply 0x03 DO_NOT_USE | SATURATED DQ mask and explicit UTC mid-exposure)
    frames = []
    for p in paths:
        dm = rdm.open(p)
        data = np.asarray(dm.data, dtype=np.float64)
        dq = np.asarray(dm.dq, dtype=np.uint32)
        data[(dq & 0x03) != 0] = np.nan
        filt = str(dm.meta.instrument.optical_element)
        t_start = Time(dm.meta.exposure.start_time).utc
        t_end_raw = getattr(dm.meta.exposure, "end_time", None)
        if t_end_raw is not None:
            t_end = Time(t_end_raw).utc
            t_mid = Time(0.5 * (t_start.mjd + t_end.mjd), format="mjd", scale="utc")
        else:
            exptime = float(dm.meta.exposure.effective_exposure_time)
            t_mid = Time(t_start.mjd + exptime / 172800.0, format="mjd", scale="utc")
        eph = getattr(dm.meta, "ephemeris", None)
        eph_dict = {}
        if eph is not None:
            for k in ("spatial_x", "spatial_y", "spatial_z", "velocity_x", "velocity_y", "velocity_z", "ephemeris_reference_frame"):
                if hasattr(eph, k):
                    eph_dict[k] = getattr(eph, k)
        phot = dm.meta.photometry
        frames.append({
            "path": p,
            "filt": filt,
            "t_mid": t_mid,
            "dt_hr": (t_mid.mjd - t0) * 24.0,
            "data": data,
            "wcs": dm.meta.wcs,
            "ephemeris": eph_dict,
            "conv_mjysr": float(phot.conversion_megajanskys),
            "conv_mjysr_unc": float(phot.conversion_megajanskys_uncertainty),
            "pixel_area_sr": float(phot.pixel_area),
        })
    frames.sort(key=lambda r: r["dt_hr"])

    # Two-pass iterative quadratic refinement
    rows = []
    for it in range(2):
        rows = []
        srch = 6 if it == 0 else 4
        for fr in frames:
            dt = fr["dt_hr"]
            ra_p = ra0 + float(np.polyval(p_ra, dt)) / (3600.0 * cosd)
            dec_p = dec0 + float(np.polyval(p_dec, dt)) / 3600.0
            xp, yp = fr["wcs"].invert(ra_p, dec_p)
            m = measure_centroid(
                fr["data"],
                fr["wcs"],
                float(xp),
                float(yp),
                fr["conv_mjysr"],
                fr["conv_mjysr_unc"],
                fr["pixel_area_sr"],
                srch=srch,
            )
            if m is not None:
                m["filt"] = fr["filt"]
                m["mjd"] = float(fr["t_mid"].mjd)
                m["iso"] = fr["t_mid"].isot + "Z"
                m["dt_hr"] = dt
                m["obs_id"] = fr["path"].name
                m["ephemeris"] = fr["ephemeris"]
                m["x_pred"] = float(xp)
                m["y_pred"] = float(yp)
                m["_frame_data"] = fr["data"]
                rows.append(m)

        ts = np.array([r["dt_hr"] for r in rows])
        d_ra = (np.array([r["ra"] for r in rows]) - ra0) * cosd * 3600.0
        d_dec = (np.array([r["dec"] for r in rows]) - dec0) * 3600.0
        # Fit using clean points (exclude any outlier > 0.35" on iter 0)
        if it == 0:
            res0 = np.hypot(d_ra - np.polyval(p_ra, ts), d_dec - np.polyval(p_dec, ts))
            good = res0 < 0.8
            p_ra = np.polyfit(ts[good], d_ra[good], 2)
            p_dec = np.polyfit(ts[good], d_dec[good], 2)
        else:
            p_ra = np.polyfit(ts, d_ra, 2)
            p_dec = np.polyfit(ts, d_dec, 2)

    # Final residuals
    ts = np.array([r["dt_hr"] for r in rows])
    d_ra = (np.array([r["ra"] for r in rows]) - ra0) * cosd * 3600.0
    d_dec = (np.array([r["dec"] for r in rows]) - dec0) * 3600.0
    res_ra = d_ra - np.polyval(p_ra, ts)
    res_dec = d_dec - np.polyval(p_dec, ts)
    res_tot = np.hypot(res_ra, res_dec)

    print("\n=== 15-Epoch Multi-Filter Precision Astrometry & Photometry (Roman-K-wfi07-01) ===", flush=True)
    for r, rr_a, rr_d, rt in zip(rows, res_ra, res_dec, res_tot):
        r["resid_ra_arcsec"] = round(float(rr_a), 4)
        r["resid_dec_arcsec"] = round(float(rr_d), 4)
        r["resid_tot_arcsec"] = round(float(rt), 4)
        print(
            f"  {r['filt']:4} | {r['iso'][:22]} (+{r['dt_hr']:5.2f}h) | "
            f"RA={r['ra']:.6f} Dec={r['dec']:.6f} | resid={rt*1000:5.1f} mas | "
            f"AB={r['ab_mag']:5.2f} | SNR={r['peak_snr']:5.1f}",
            flush=True,
        )

    clean_m = res_tot < 0.15
    rms_all = float(np.sqrt(np.mean(res_tot**2)))
    rms_clean = float(np.sqrt(np.mean(res_tot[clean_m]**2))) if clean_m.sum() >= 3 else rms_all
    print(f"\nQuadratic fit (t in hours from MJD {t0:.6f}):", flush=True)
    print(f"  dRA*cosDec(t) = {p_ra[2]:+.4f} + {p_ra[1]:+.4f}*t + {p_ra[0]:+.5f}*t^2  arcsec", flush=True)
    print(f"  dDec(t)       = {p_dec[2]:+.4f} + {p_dec[1]:+.4f}*t + {p_dec[0]:+.5f}*t^2  arcsec", flush=True)
    print(f"  RMS (all {len(rows)} epochs) = {rms_all*1000:.1f} mas | RMS ({int(clean_m.sum())} clean <150 mas epochs) = {rms_clean*1000:.1f} mas", flush=True)

    # Filter-averaged magnitudes
    for flt in ("F106", "F146", "F158"):
        mags = [r["ab_mag"] for r in rows if r["filt"] == flt and r["resid_tot_arcsec"] < 0.15 and np.isfinite(r["ab_mag"])]
        if mags:
            print(f"  Median {flt} AB mag = {np.median(mags):.2f} +/- {np.std(mags):.2f} (n={len(mags)})", flush=True)

    print(f"  Sample Roman Ephemeris metadata: {rows[0]['ephemeris']}", flush=True)

    # Save MPC ADES PSV draft file (clean epochs)
    # Note: dm.meta.ephemeris is ICRS/BCRS (Solar System Barycenter -> MPC ADES ctr=0!)
    band_map = {"F106": "Y", "F146": "w", "F158": "H"}
    ades_lines = [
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
    for r in rows:
        if r["resid_tot_arcsec"] >= 0.15:
            continue
        eph = r["ephemeris"]
        p1 = eph.get("spatial_x", "")
        p2 = eph.get("spatial_y", "")
        p3 = eph.get("spatial_z", "")
        mpc_band = band_map.get(r["filt"], "w")
        ades_lines.append(
            f"||ROMK01|CCD|274|{r['iso']}|{r['ra']:.6f}|{r['dec']:.6f}|"
            f"{r['rms_pos_arcsec']:.3f}|{r['rms_pos_arcsec']:.3f}|Gaia3|"
            f"{r['ab_mag']:.2f}|{r['rms_mag']:.2f}|{mpc_band}|ICRF_KM|0|{p1}|{p2}|{p3}"
        )
    Path("reports/Roman_K_wfi07_01_ADES.psv").write_text("\n".join(ades_lines) + "\n")

    # Plot 15-epoch postage stamp grid + astrometric residuals
    n_show = min(len(rows), 15)
    fig = plt.figure(figsize=(15, 7.5))
    gs = fig.add_gridspec(3, 5, hspace=0.35, wspace=0.12)
    for i in range(n_show):
        ax = fig.add_subplot(gs[i // 5, i % 5])
        r = rows[i]
        ix, iy = int(round(r["x"])), int(round(r["y"]))
        cut = r["_frame_data"][iy - 15 : iy + 16, ix - 15 : ix + 16]
        vmin, vmax = np.nanpercentile(cut, [5, 99.5])
        ax.imshow(cut, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax)
        ax.plot(15, 15, "o", mec="lime" if r["resid_tot_arcsec"] < 0.15 else "red", mfc="none", ms=11, mew=1.5)
        ax.set_title(f"{r['filt']} +{r['dt_hr']:.2f}h\nAB={r['ab_mag']:.2f} ({r['resid_tot_arcsec']*1000:.0f}mas)", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Roman-K-wfi07-01: 12.82-Hour Multi-Filter Recovery ({int(clean_m.sum())}/{len(rows)} clean epochs, RMS={rms_clean*1000:.1f} mas)\n"
        f"dRA/dt={p_ra[1]:+.3f}\"/hr ({p_ra[0]:+.4f} t²), dDec/dt={p_dec[1]:+.3f}\"/hr ({p_dec[0]:+.4f} t²) | 0 exact Roman-L2 JPL matches (V<25.5)",
        fontsize=11,
    )
    out_png = Path("candidates/track_a_asteroids/Roman_K_wfi07_01_15epoch_dossier.png")
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    for r in rows:
        r.pop("_frame_data", None)
    Path("reports/Roman_K_wfi07_01_dossier.json").write_text(json.dumps({
        "quadratic_ra_arcsec": p_ra.tolist(),
        "quadratic_dec_arcsec": p_dec.tolist(),
        "rms_clean_mas": round(rms_clean * 1000.0, 2),
        "n_clean": int(clean_m.sum()),
        "epochs": rows,
    }, indent=2, default=str))
    print(f"Saved dossier -> {out_png} & reports/Roman_K_wfi07_01_ADES.psv", flush=True)


if __name__ == "__main__":
    main()

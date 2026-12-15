"""Full-FoV (All 18 WFI Detectors = 0.281 deg^2) Dual-Filter GPU Shift-and-Stack KBO Survey.

Runs on an NVIDIA RTX 5060 Ti (PyTorch CUDA), detector by detector, resumable and disk-safe:
1. Streams 24 evenly-spaced F158 frames (~4.0 hr baseline) for detector `det`, aligns onto frame 0,
   masks static stars + 0x03 DQ pixels, applies matched PSF filter, and searches 308 retrograde
   TNO/Centaur/Sednoid velocities via trimmed-mean stacking (dropping top-2/bottom-2).
2. Verifies every >= 7.5 sigma peak with First-Half / Second-Half sub-stacks (>= 4.0 sigma each)
   and measures calibrated total F158 AB magnitude (with empirical -0.2178 mag aperture correction).
3. For detectors with >= 1 split-half-verified F158 candidate, streams 24 evenly-spaced F106 frames
   (~3.8 hr baseline, ~5.76 hr earlier) and runs targeted cross-filter F106 confirmation
   (requiring F106 SNR >= 6.0, H1 >= 3.5, H2 >= 3.5), measuring calibrated total F106 AB magnitude
   (with empirical -0.1729 mag aperture correction), (F106 - F158) near-IR color, and ~9.8-hr
   dual-filter velocity.
4. Saves incremental checkpoint JSON + side-by-side F158/F106 verification cards, then cleans up
   the temporary detector ASDF cache to keep disk footprint < 4 GB.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import roman_datamodels as rdm
import torch
import torch.nn.functional as F
from astropy.stats import sigma_clipped_stats
from astropy.time import Time

from track_a_gpu_shift_stack import compute_wcs_jacobian_and_shifts


MAST_DL = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:ROMAN/product/{obs_id}_cal.asdf"
APCORR_F158 = -0.2178
APCORR_F106 = -0.1729


def download_to_dir(obs_id: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reuse any already-cached file across data/ if present
    existing = list(Path("data").rglob(f"{obs_id}_cal.asdf"))
    if existing:
        return existing[0]
    out_path = out_dir / f"{obs_id}_cal.asdf"
    url = MAST_DL.format(obs_id=obs_id)
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(out_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            return out_path
        except Exception:
            if out_path.exists():
                out_path.unlink()
            if attempt == 2:
                raise
            time.sleep(2.0)
    return out_path


def select_stack_obs_ids(df: pd.DataFrame, det: str, filt: str, ra0: float, dec0: float, n_frames: int = 24) -> list[str]:
    sub = df[
        (df["det"] == det)
        & (df["filters"] == filt)
        & (np.hypot((df["s_ra"] - ra0) * np.cos(np.deg2rad(dec0)), df["s_dec"] - dec0) < 0.08)
    ].sort_values("t_min")
    idx = np.linspace(0, len(sub) - 1, min(n_frames, len(sub))).astype(int)
    return sub.iloc[idx]["obs_id"].tolist()


def build_gpu_stack_cubes(paths: list[Path], device: torch.device, psf_sigma: float) -> dict:
    frames_meta = []
    raw_list = []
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
        phot = dm.meta.photometry
        frames_meta.append({
            "t_mid": t_mid,
            "wcs": dm.meta.wcs,
            "rms": float(std),
            "conv_mjysr": float(phot.conversion_megajanskys),
            "pixel_area_sr": float(phot.pixel_area),
        })
        raw_list.append(sub)

    t0_mjd = frames_meta[0]["t_mid"].mjd
    dt_hrs = np.array([(fm["t_mid"].mjd - t0_mjd) * 24.0 for fm in frames_meta], dtype=np.float64)
    J, dither_shifts = compute_wcs_jacobian_and_shifts(frames_meta)
    N, H, W = len(raw_list), raw_list[0].shape[0], raw_list[0].shape[1]

    cube = torch.empty((N, H, W), dtype=torch.float32, device=device)
    for k, (img, (dx, dy)) in enumerate(zip(raw_list, dither_shifts)):
        t_img = torch.from_numpy(img).to(device)
        rx, ry = -int(round(dx)), -int(round(dy))
        t_img = torch.roll(t_img, shifts=(ry, rx), dims=(0, 1))
        if ry > 0:
            t_img[:ry, :] = float("nan")
        elif ry < 0:
            t_img[ry:, :] = float("nan")
        if rx > 0:
            t_img[:, :rx] = float("nan")
        elif rx < 0:
            t_img[:, rx:] = float("nan")
        cube[k] = t_img
    del raw_list

    med_sky = torch.nanmedian(cube, dim=0).values
    med_rms = float(np.median([f["rms"] for f in frames_meta]))
    star_mask = (med_sky > 4.0 * med_rms) | ~torch.isfinite(med_sky)
    star_mask_dil = F.max_pool2d(star_mask.float()[None, None], kernel_size=9, stride=1, padding=4)[0, 0] > 0.5

    diff_dns = cube - med_sky[None, :, :]
    bad_3d = ~torch.isfinite(diff_dns) | star_mask_dil[None, :, :]
    diff_dns[bad_3d] = 0.0
    del cube

    diff_snr = diff_dns.clone()
    for k in range(N):
        diff_snr[k] /= float(frames_meta[k]["rms"])

    ky, kx = torch.meshgrid(torch.arange(-2, 3, device=device), torch.arange(-2, 3, device=device), indexing="ij")
    psf_k = torch.exp(-0.5 * (kx**2 + ky**2) / (psf_sigma**2))
    psf_k = psf_k / torch.sqrt(torch.sum(psf_k**2))
    mf_cube = F.conv2d(diff_snr[:, None, :, :], psf_k[None, None, :, :], padding=2)[:, 0, :, :]
    mf_cube[:, :24, :] = 0.0
    mf_cube[:, -24:, :] = 0.0
    mf_cube[:, :, :24] = 0.0
    mf_cube[:, :, -24:] = 0.0
    del diff_snr
    torch.cuda.empty_cache()

    return {
        "frames_meta": frames_meta,
        "dt_hrs": dt_hrs,
        "J": J,
        "mf_cube": mf_cube,
        "diff_dns": diff_dns,
        "med_sky_np": med_sky.cpu().numpy(),
    }


def measure_stack_ab_mag(
    diff_dns: torch.Tensor,
    xd: int,
    yd: int,
    vpx: float,
    vpy: float,
    dt_hrs: np.ndarray,
    conv_mjysr: float,
    pixel_area_sr: float,
    apcorr_mag: float,
    trim_k: int = 2,
) -> float | None:
    N, H, W = diff_dns.shape
    dns_stack = np.zeros((N, 15, 15), dtype=np.float32)
    for k in range(N):
        cx_k = xd + int(round(vpx * dt_hrs[k]))
        cy_k = yd + int(round(vpy * dt_hrs[k]))
        if 7 <= cx_k < W - 8 and 7 <= cy_k < H - 8:
            dns_stack[k] = diff_dns[k, cy_k - 7 : cy_k + 8, cx_k - 7 : cx_k + 8].cpu().numpy()
    dns_mean = np.sort(dns_stack, axis=0)[trim_k:-trim_k].mean(axis=0)
    yy_a, xx_a = np.mgrid[:15, :15]
    rr_a = np.hypot(xx_a - 7.0, yy_a - 7.0)
    ap_dns = float(np.sum(dns_mean[rr_a <= 2.5]))
    flux_jy = ap_dns * conv_mjysr * 1e6 * pixel_area_sr
    return round(float(-2.5 * np.log10(flux_jy / 3631.0)) + apcorr_mag, 2) if flux_jy > 0 else None


def process_detector(det: str, df: pd.DataFrame, device: torch.device, out_img_dir: Path) -> dict:
    t0_det = time.time()
    print(f"\n==================== GPU Shift-and-Stack Survey: {det} ====================", flush=True)
    sub158 = df[(df["det"] == det) & (df["filters"] == "F158")]
    ra0_med, dec0_med = float(sub158["s_ra"].median()), float(sub158["s_dec"].median())
    f158_oids = select_stack_obs_ids(df, det, "F158", ra0_med, dec0_med, n_frames=24)

    tmp_dir = Path("data/roman_gpu_tmp") / det
    f158_dir = tmp_dir / "f158"
    with ThreadPoolExecutor(max_workers=6) as ex:
        f158_paths = list(ex.map(lambda oid: download_to_dir(oid, f158_dir), f158_oids))

    f158 = build_gpu_stack_cubes(f158_paths, device, psf_sigma=0.85)
    mf_cube = f158["mf_cube"]
    diff_dns = f158["diff_dns"]
    dt_hrs = f158["dt_hrs"]
    J = f158["J"]
    wcs0 = f158["frames_meta"][0]["wcs"]
    t_f158_0 = f158["frames_meta"][0]["t_mid"]
    conv0 = f158["frames_meta"][0]["conv_mjysr"]
    pix0 = f158["frames_meta"][0]["pixel_area_sr"]
    N, H, W = mf_cube.shape

    vx_grid = np.arange(-1.50, -0.19, 0.06)
    vy_grid = np.arange(-0.60, +0.19, 0.06)
    n_trials = len(vx_grid) * len(vy_grid)
    trim_k = 2
    n_keep = N - 2 * trim_k
    snr_norm = float(np.sqrt(n_keep) / 1.03)

    best_snr = torch.full((H, W), -1e9, dtype=torch.float32, device=device)
    best_vx = torch.zeros((H, W), dtype=torch.float32, device=device)
    best_vy = torch.zeros((H, W), dtype=torch.float32, device=device)
    shifted = torch.empty_like(mf_cube)

    t_gpu0 = time.time()
    for vx in vx_grid:
        for vy in vy_grid:
            vpx = J[0, 0] * vx + J[0, 1] * vy
            vpy = J[1, 0] * vx + J[1, 1] * vy
            for k in range(N):
                sx = -int(round(vpx * dt_hrs[k]))
                sy = -int(round(vpy * dt_hrs[k]))
                shifted[k] = torch.roll(mf_cube[k], shifts=(sy, sx), dims=(0, 1))
            top_v = torch.topk(shifted, k=trim_k, dim=0, largest=True).values.sum(dim=0)
            bot_v = torch.topk(shifted, k=trim_k, dim=0, largest=False).values.sum(dim=0)
            stack = ((shifted.sum(dim=0) - top_v - bot_v) / n_keep) * snr_norm
            better = stack > best_snr
            best_snr = torch.where(better, stack, best_snr)
            best_vx = torch.where(better, float(vx), best_vx)
            best_vy = torch.where(better, float(vy), best_vy)
    torch.cuda.synchronize()
    print(f"  [{det}] F158 GPU search ({n_trials} velocities) finished in {time.time() - t_gpu0:.1f}s", flush=True)

    pool_max = F.max_pool2d(best_snr[None, None], kernel_size=15, stride=1, padding=7)[0, 0]
    is_peak = (best_snr == pool_max) & (best_snr >= 7.5)
    is_peak[:40, :] = False
    is_peak[-40:, :] = False
    is_peak[:, :40] = False
    is_peak[:, -40:] = False
    py_idx, px_idx = torch.where(is_peak)
    p_snrs = best_snr[py_idx, px_idx].cpu().numpy()
    order = np.argsort(-p_snrs)

    f158_cands = []
    for idx in order[:40]:
        py_i, px_i = int(py_idx[idx].item()), int(px_idx[idx].item())
        vx_i = float(best_vx[py_i, px_i].item())
        vy_i = float(best_vy[py_i, px_i].item())
        vpx = J[0, 0] * vx_i + J[0, 1] * vy_i
        vpy = J[1, 0] * vx_i + J[1, 1] * vy_i
        cut_stack = np.zeros((N, 31, 31), dtype=np.float32)
        for k in range(N):
            cx_k, cy_k = px_i + int(round(vpx * dt_hrs[k])), py_i + int(round(vpy * dt_hrs[k]))
            if 15 <= cx_k < W - 16 and 15 <= cy_k < H - 16:
                cut_stack[k] = mf_cube[k, cy_k - 15 : cy_k + 16, cx_k - 15 : cx_k + 16].cpu().numpy()
        full_s = np.sort(cut_stack, axis=0)[trim_k:-trim_k].mean(axis=0) * snr_norm
        h1_s = np.sort(cut_stack[: N // 2], axis=0)[1:-1].mean(axis=0) * float(np.sqrt(N // 2 - 2) / 1.03)
        h2_s = np.sort(cut_stack[N // 2 :], axis=0)[1:-1].mean(axis=0) * float(np.sqrt(N - N // 2 - 2) / 1.03)
        snr_full = float(full_s[15, 15])
        snr_h1 = float(np.max(h1_s[13:18, 13:18]))
        snr_h2 = float(np.max(h2_s[13:18, 13:18]))
        if snr_h1 < 4.0 or snr_h2 < 4.0:
            continue
        f158_ab = measure_stack_ab_mag(diff_dns, px_i, py_i, vpx, vpy, dt_hrs, conv0, pix0, APCORR_F158, trim_k)
        ra_0, dec_0 = wcs0(float(px_i), float(py_i))
        f158_cands.append({
            "id": f"GPU-{det}-{len(f158_cands) + 1:02d}",
            "detector": det,
            "f158_ra_t0": round(float(ra_0), 6),
            "f158_dec_t0": round(float(dec_0), 6),
            "f158_vx": round(vx_i, 3),
            "f158_vy": round(vy_i, 3),
            "f158_snr_full": round(snr_full, 2),
            "f158_snr_h1": round(snr_h1, 2),
            "f158_snr_h2": round(snr_h2, 2),
            "f158_total_ab": f158_ab,
            "_f158_full": full_s,
            "_f158_sky": f158["med_sky_np"][py_i - 15 : py_i + 16, px_i - 15 : px_i + 16],
        })

    print(f"  [{det}] Split-half verified F158 candidates: {len(f158_cands)} (from {len(order)} raw >=7.5s peaks)", flush=True)
    # Free F158 GPU memory before loading F106
    del mf_cube, diff_dns, shifted, best_snr, best_vx, best_vy, f158
    torch.cuda.empty_cache()

    confirmed_list = []
    if f158_cands:
        f106_oids = select_stack_obs_ids(df, det, "F106", ra0_med, dec0_med, n_frames=24)
        f106_dir = tmp_dir / "f106"
        with ThreadPoolExecutor(max_workers=6) as ex:
            f106_paths = list(ex.map(lambda oid: download_to_dir(oid, f106_dir), f106_oids))
        f106 = build_gpu_stack_cubes(f106_paths, device, psf_sigma=0.80)
        mf106 = f106["mf_cube"]
        dns106 = f106["diff_dns"]
        dt106 = f106["dt_hrs"]
        J106 = f106["J"]
        wcs106 = f106["frames_meta"][0]["wcs"]
        t_f106_0 = f106["frames_meta"][0]["t_mid"]
        conv106 = f106["frames_meta"][0]["conv_mjysr"]
        pix106 = f106["frames_meta"][0]["pixel_area_sr"]
        dt_back_hr = (t_f106_0.mjd - t_f158_0.mjd) * 24.0
        N106, H106, W106 = mf106.shape
        snr_norm106 = float(np.sqrt(N106 - 2 * trim_k) / 1.03)

        for c in f158_cands:
            ra_158, dec_158 = c["f158_ra_t0"], c["f158_dec_t0"]
            vx_e, vy_e = c["f158_vx"], c["f158_vy"]
            cosd = float(np.cos(np.deg2rad(dec_158)))
            ra_p = ra_158 + (vx_e * dt_back_hr + 0.5 * 0.0028 * dt_back_hr**2) / (3600.0 * cosd)
            dec_p = dec_158 + (vy_e * dt_back_hr + 0.5 * 0.0006 * dt_back_hr**2) / 3600.0
            xp_p, yp_p = wcs106.invert(ra_p, dec_p)
            if not (np.isfinite(xp_p) and np.isfinite(yp_p)):
                c["f106_confirmed"] = False
                continue
            xp_i, yp_i = int(round(float(xp_p))), int(round(float(yp_p)))
            srch_r = 14
            patch_r = srch_r + 15
            if xp_i < patch_r + 2 or xp_i >= W106 - patch_r - 2 or yp_i < patch_r + 2 or yp_i >= H106 - patch_r - 2:
                c["f106_confirmed"] = False
                continue

            best = {"snr": -1e9}
            for dvx in (-0.08, -0.04, 0.0, 0.04, 0.08):
                for dvy in (-0.08, -0.04, 0.0, 0.04, 0.08):
                    vxt, vyt = vx_e + dvx, vy_e + dvy
                    vpx = J106[0, 0] * vxt + J106[0, 1] * vyt
                    vpy = J106[1, 0] * vxt + J106[1, 1] * vyt
                    sp = np.zeros((N106, 2 * patch_r + 1, 2 * patch_r + 1), dtype=np.float32)
                    for k in range(N106):
                        cx_k, cy_k = xp_i + int(round(vpx * dt106[k])), yp_i + int(round(vpy * dt106[k]))
                        if patch_r <= cx_k < W106 - patch_r - 1 and patch_r <= cy_k < H106 - patch_r - 1:
                            sp[k] = mf106[k, cy_k - patch_r : cy_k + patch_r + 1, cx_k - patch_r : cx_k + patch_r + 1].cpu().numpy()
                    fp = np.sort(sp, axis=0)[trim_k:-trim_k].mean(axis=0) * snr_norm106
                    inner = fp[15 : 15 + 2 * srch_r + 1, 15 : 15 + 2 * srch_r + 1]
                    iy_l, ix_l = np.unravel_index(np.argmax(inner), inner.shape)
                    pk = float(inner[iy_l, ix_l])
                    if pk > best["snr"]:
                        best = {
                            "snr": pk, "vx": vxt, "vy": vyt,
                            "xd": xp_i - srch_r + int(ix_l), "yd": yp_i - srch_r + int(iy_l),
                            "dx": int(ix_l) - srch_r, "dy": int(iy_l) - srch_r,
                            "sp": sp, "ixc": 15 + int(ix_l), "iyc": 15 + int(iy_l),
                        }

            cut106 = best["sp"][:, best["iyc"] - 15 : best["iyc"] + 16, best["ixc"] - 15 : best["ixc"] + 16]
            full106 = np.sort(cut106, axis=0)[trim_k:-trim_k].mean(axis=0) * snr_norm106
            h1_106 = np.sort(cut106[: N106 // 2], axis=0)[1:-1].mean(axis=0) * float(np.sqrt(N106 // 2 - 2) / 1.03)
            h2_106 = np.sort(cut106[N106 // 2 :], axis=0)[1:-1].mean(axis=0) * float(np.sqrt(N106 - N106 // 2 - 2) / 1.03)
            s_full = float(full106[15, 15])
            s_h1 = float(np.max(h1_106[13:18, 13:18]))
            s_h2 = float(np.max(h2_106[13:18, 13:18]))
            xd, yd = best["xd"], best["yd"]
            vpx = J106[0, 0] * best["vx"] + J106[0, 1] * best["vy"]
            vpy = J106[1, 0] * best["vx"] + J106[1, 1] * best["vy"]
            f106_ab = measure_stack_ab_mag(dns106, xd, yd, vpx, vpy, dt106, conv106, pix106, APCORR_F106, trim_k)
            ra_106, dec_106 = wcs106(float(xd), float(yd))
            vx_dual = float((ra_158 - ra_106) * cosd * 3600.0 / (-dt_back_hr))
            vy_dual = float((dec_158 - dec_106) * 3600.0 / (-dt_back_hr))
            pred_off = float(np.hypot(best["dx"], best["dy"]) * 0.11)
            conf = bool(s_full >= 6.0 and s_h1 >= 3.5 and s_h2 >= 3.5 and vx_dual < -0.20 and pred_off < 0.60)
            yh = round(f106_ab - c["f158_total_ab"], 2) if (f106_ab is not None and c["f158_total_ab"] is not None) else None

            c.update({
                "f106_confirmed": conf,
                "f106_ra_t0": round(float(ra_106), 6),
                "f106_dec_t0": round(float(dec_106), 6),
                "f106_pred_offset_arcsec": round(pred_off, 2),
                "f106_snr_full": round(s_full, 2),
                "f106_snr_h1": round(s_h1, 2),
                "f106_snr_h2": round(s_h2, 2),
                "f106_total_ab": f106_ab,
                "color_F106_minus_F158": yh,
                "dual_vx_arcsec_hr": round(vx_dual, 4),
                "dual_vy_arcsec_hr": round(vy_dual, 4),
            })
            tag = "CONFIRMED" if conf else "UNCONFIRMED"
            print(
                f"    [{tag:11}] {c['id']} | F158={c['f158_snr_full']:4.1f}σ ({c['f158_total_ab']}) | "
                f"F106={s_full:4.1f}σ ({f106_ab}, H1={s_h1:4.1f}, H2={s_h2:4.1f}) | "
                f"off={pred_off:.2f}\" | Y-H={yh} | 9.8h v=({vx_dual:+.4f}, {vy_dual:+.4f})\"/hr",
                flush=True,
            )
            if conf:
                out_img_dir.mkdir(parents=True, exist_ok=True)
                fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
                panels = [
                    (c["_f158_full"], f"F158 24-Frame\nSNR={c['f158_snr_full']:.1f}σ (AB={c['f158_total_ab']})"),
                    (full106, f"F106 24-Frame (-5.8h)\nSNR={s_full:.1f}σ (AB={f106_ab})"),
                    (h1_106, f"F106 Half 1\nSNR={s_h1:.1f}σ"),
                    (f106["med_sky_np"][yd - 15 : yd + 16, xd - 15 : xd + 16], "F106 Static Sky Median"),
                ]
                for ax, (im, ttl) in zip(axes, panels):
                    vmin, vmax = np.nanpercentile(im, [5, 99.5])
                    ax.imshow(im, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax)
                    ax.plot(15, 15, "o", mec="lime", mfc="none", ms=12, mew=1.5)
                    ax.set_title(ttl, fontsize=8.5)
                    ax.set_xticks([])
                    ax.set_yticks([])
                fig.suptitle(
                    f"{c['id']} Dual-Filter KBO | 9.8h v=({vx_dual:+.4f}, {vy_dual:+.4f})\"/hr | "
                    f"F106={f106_ab}, F158={c['f158_total_ab']} (Y-H={yh}) | pred off={pred_off:.2f}\"",
                    fontsize=9.5,
                )
                png_p = out_img_dir / f"{c['id']}_dual_F158_{c['f158_snr_full']:.1f}_F106_{s_full:.1f}.png"
                plt.savefig(png_p, dpi=140, bbox_inches="tight")
                plt.close(fig)
                c["card_png"] = str(png_p)
                confirmed_list.append(c)

        del mf106, dns106, f106
        torch.cuda.empty_cache()

    # Strip temporary numpy arrays before JSON serialization
    for c in f158_cands:
        c.pop("_f158_full", None)
        c.pop("_f158_sky", None)

    # Clean up temporary detector ASDF directory to keep disk footprint low
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "detector": det,
        "ra_center": round(ra0_med, 4),
        "dec_center": round(dec0_med, 4),
        "n_f158_split_half": len(f158_cands),
        "n_dual_filter_confirmed": len(confirmed_list),
        "wall_sec": round(time.time() - t0_det, 1),
        "candidates": f158_cands,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detectors", nargs="*", default=[f"wfi{i:02d}" for i in range(1, 19)])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet("data/roman_pid1083_obs.parquet")
    df["det"] = df["obs_id"].astype(str).str.extract(r"_(wfi\d\d)_")

    out_json = Path("reports/track_a_gpu_survey_all18.json")
    out_img_dir = Path("candidates/track_a_gpu_survey")
    state = json.loads(out_json.read_text()) if out_json.exists() else {"detectors": {}}

    for det in args.detectors:
        if det in state["detectors"]:
            print(f"Skipping {det} (already completed in {out_json}).", flush=True)
            continue
        res = process_detector(det, df, device, out_img_dir)
        state["detectors"][det] = res
        total_conf = sum(d["n_dual_filter_confirmed"] for d in state["detectors"].values())
        state["summary"] = {
            "n_detectors_completed": len(state["detectors"]),
            "total_dual_filter_confirmed_kbos": total_conf,
        }
        out_json.write_text(json.dumps(state, indent=2))
        print(
            f"  >>> Checkpoint saved ({len(state['detectors'])}/18 detectors done, "
            f"{total_conf} total dual-filter confirmed KBOs so far!)",
            flush=True,
        )


if __name__ == "__main__":
    main()

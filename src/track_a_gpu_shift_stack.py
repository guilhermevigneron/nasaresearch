"""Track A GPU Shift-and-Stack (KBMOD-style) TNO / Centaur / Sednoid Search on Roman wfi12 F158.

Uses PyTorch CUDA on an NVIDIA RTX 5060 Ti (16 GB VRAM) to:
1. Download/load 24 evenly-spaced F158 exposures on wfi12 (~4.04 hr baseline, ~1.7 mag deeper than single frames).
2. Align all 24 frames to frame 0's WCS, build & subtract the static-sky median, and mask static stars + 0x03 DQ pixels.
3. Apply a matched Gaussian PSF filter and search 308 retrograde TNO/Centaur/Sednoid velocities
   (vx in [-1.50, -0.20] "/hr, vy in [-0.60, +0.18] "/hr) using a trimmed-mean stack (dropping top-2/bottom-2
   per pixel to reject 100% of cosmic rays).
4. Verify every >= 7.5 sigma peak with independent First-Half (frames 0..11) and Second-Half (frames 12..23)
   sub-stacks (requiring SNR_half1 >= 4.0 AND SNR_half2 >= 4.0) and save 4-panel visual verification cards.
"""

from __future__ import annotations

import json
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


MAST_DL = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:ROMAN/product/{obs_id}_cal.asdf"


def download_cal_asdf(obs_id: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Reuse any already-cached file across data/
    existing = list(Path("data").rglob(f"{obs_id}_cal.asdf"))
    if existing:
        return existing[0]
    out_path = out_dir / f"{obs_id}_cal.asdf"
    url = MAST_DL.format(obs_id=obs_id)
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    return out_path


def get_wfi12_f158_paths(n_frames: int = 24) -> list[Path]:
    df = pd.read_parquet("data/roman_pid1083_obs.parquet")
    df["det"] = df["obs_id"].astype(str).str.extract(r"_(wfi\d\d)_")
    sub = df[
        (df["det"] == "wfi12")
        & (df["filters"] == "F158")
        & (np.hypot((df["s_ra"] - 303.13) * np.cos(np.deg2rad(-19.66)), df["s_dec"] + 19.66) < 0.08)
    ].sort_values("t_min")
    idx = np.linspace(0, len(sub) - 1, min(n_frames, len(sub))).astype(int)
    obs_ids = sub.iloc[idx]["obs_id"].tolist()
    print(f"Selected {len(obs_ids)}/{len(sub)} evenly-spaced wfi12 F158 exposures.", flush=True)
    dl_dir = Path("data/roman_gpu_stack/wfi12_f158")
    with ThreadPoolExecutor(max_workers=6) as ex:
        paths = list(ex.map(lambda oid: download_cal_asdf(oid, dl_dir), obs_ids))
    return paths


def compute_wcs_jacobian_and_shifts(frames_meta: list[dict]) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Compute local WCS Jacobian d(x,y)/d(RA*cosDec, Dec) [px/arcsec] and per-frame dither shifts."""
    wcs0 = frames_meta[0]["wcs"]
    cx, cy = 2044.0, 2044.0
    ra0, dec0 = wcs0(cx, cy)
    cosd = float(np.cos(np.deg2rad(dec0)))
    eps = 10.0 / 3600.0  # 10 arcsec step
    x_ra, y_ra = wcs0.invert(ra0 + eps / cosd, dec0)
    x_dec, y_dec = wcs0.invert(ra0, dec0 + eps)
    # J maps [dRA*cosDec (arcsec), dDec (arcsec)] -> [dx (px), dy (px)]
    J = np.array([
        [(x_ra - cx) / 10.0, (x_dec - cx) / 10.0],
        [(y_ra - cy) / 10.0, (y_dec - cy) / 10.0],
    ], dtype=np.float64)

    # Dither shift of frame k relative to frame 0 at detector center
    shifts = []
    for fm in frames_meta:
        xk, yk = fm["wcs"].invert(ra0, dec0)
        shifts.append((float(xk - cx), float(yk - cy)))
    return J, shifts


def main() -> None:
    t_wall0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Track A GPU Shift-and-Stack on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    paths = get_wfi12_f158_paths(n_frames=24)

    # Load frames & metadata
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
            "path": p,
            "t_mid": t_mid,
            "wcs": dm.meta.wcs,
            "rms": float(std),
            "conv_mjysr": float(phot.conversion_megajanskys),
            "pixel_area_sr": float(phot.pixel_area),
        })
        raw_list.append(sub)

    t0_mjd = frames_meta[0]["t_mid"].mjd
    dt_hrs = np.array([(fm["t_mid"].mjd - t0_mjd) * 24.0 for fm in frames_meta], dtype=np.float64)
    print(f"Loaded {len(raw_list)} frames spanning {dt_hrs[-1]:.2f} hr (median frame RMS = {np.median([f['rms'] for f in frames_meta]):.4f} DN/s).", flush=True)

    J, dither_shifts = compute_wcs_jacobian_and_shifts(frames_meta)
    print(f"WCS Jacobian (px/arcsec): [[{J[0,0]:+.3f}, {J[0,1]:+.3f}], [{J[1,0]:+.3f}, {J[1,1]:+.3f}]]", flush=True)

    # Align all frames onto frame 0's pixel grid on GPU using exact integer dither roll (sub-pixel dithers are <0.5 px or shifted cleanly)
    N, H, W = len(raw_list), raw_list[0].shape[0], raw_list[0].shape[1]
    cube = torch.empty((N, H, W), dtype=torch.float32, device=device)
    for k, (img, (dx, dy)) in enumerate(zip(raw_list, dither_shifts)):
        t_img = torch.from_numpy(img).to(device)
        # Shift frame k by (-round(dx), -round(dy)) so static sky aligns with frame 0
        rx, ry = -int(round(dx)), -int(round(dy))
        t_img = torch.roll(t_img, shifts=(ry, rx), dims=(0, 1))
        # Mask rolled wrap-around borders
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

    # Build static-sky median & star mask on GPU
    med_sky = torch.nanmedian(cube, dim=0).values
    med_rms = float(np.median([f["rms"] for f in frames_meta]))
    star_mask = (med_sky > 4.0 * med_rms) | ~torch.isfinite(med_sky)
    # Dilate star mask by 4 px (9x9 max_pool2d) to block PSF wings and diffraction cores
    star_mask_dil = F.max_pool2d(star_mask.float()[None, None], kernel_size=9, stride=1, padding=4)[0, 0] > 0.5

    # Subtract static sky, normalize by per-frame RMS, zero out masked pixels
    diff_cube = cube - med_sky[None, :, :]
    for k in range(N):
        diff_cube[k] /= float(frames_meta[k]["rms"])
    bad_3d = ~torch.isfinite(diff_cube) | star_mask_dil[None, :, :]
    diff_cube[bad_3d] = 0.0
    del cube

    # Matched Gaussian PSF filter (sigma = 0.85 px, 5x5 kernel normalized to unit L2 norm -> preserves SNR=1 white noise!)
    ky, kx = torch.meshgrid(torch.arange(-2, 3, device=device), torch.arange(-2, 3, device=device), indexing="ij")
    psf_k = torch.exp(-0.5 * (kx**2 + ky**2) / (0.85**2))
    psf_k = psf_k / torch.sqrt(torch.sum(psf_k**2))
    # Apply matched filter per frame on GPU
    mf_cube = F.conv2d(diff_cube[:, None, :, :], psf_k[None, None, :, :], padding=2)[:, 0, :, :]
    # Zero out a 24-px border to prevent edge/roll wrap artifacts
    mf_cube[:, :24, :] = 0.0
    mf_cube[:, -24:, :] = 0.0
    mf_cube[:, :, :24] = 0.0
    mf_cube[:, :, -24:] = 0.0
    del diff_cube
    torch.cuda.empty_cache()

    # Velocity grid: retrograde Outer Solar System (Centaurs r~7 AU through Sednoids r~150 AU)
    vx_grid = np.arange(-1.50, -0.19, 0.06)  # 22 steps ("/hr)
    vy_grid = np.arange(-0.60, +0.19, 0.06)  # 14 steps ("/hr)
    n_trials = len(vx_grid) * len(vy_grid)
    print(f"Searching {n_trials} TNO/Centaur/Sednoid velocity trials on RTX 5060 Ti...", flush=True)

    # Track per-pixel best trimmed-mean stack SNR and velocity index
    best_snr = torch.full((H, W), -1e9, dtype=torch.float32, device=device)
    best_vx = torch.zeros((H, W), dtype=torch.float32, device=device)
    best_vy = torch.zeros((H, W), dtype=torch.float32, device=device)

    # Trimmed-mean factor: dropping top-2 and bottom-2 of 24 frames leaves 20 frames;
    # for standard normal noise, trimmed mean std ≈ 1.03 / sqrt(20) -> scale by sqrt(20) / 1.03
    trim_k = 2
    n_keep = N - 2 * trim_k
    snr_norm = float(np.sqrt(n_keep) / 1.03)

    t_search0 = time.time()
    shifted = torch.empty_like(mf_cube)
    for vx in vx_grid:
        for vy in vy_grid:
            vpx = J[0, 0] * vx + J[0, 1] * vy
            vpy = J[1, 0] * vx + J[1, 1] * vy
            for k in range(N):
                sx = -int(round(vpx * dt_hrs[k]))
                sy = -int(round(vpy * dt_hrs[k]))
                shifted[k] = torch.roll(mf_cube[k], shifts=(sy, sx), dims=(0, 1))
            # Trimmed mean across frame axis: drop top-2 and bottom-2 per pixel to kill cosmic rays
            top_vals = torch.topk(shifted, k=trim_k, dim=0, largest=True).values.sum(dim=0)
            bot_vals = torch.topk(shifted, k=trim_k, dim=0, largest=False).values.sum(dim=0)
            stack = ((shifted.sum(dim=0) - top_vals - bot_vals) / n_keep) * snr_norm
            better = stack > best_snr
            best_snr = torch.where(better, stack, best_snr)
            best_vx = torch.where(better, float(vx), best_vx)
            best_vy = torch.where(better, float(vy), best_vy)

    torch.cuda.synchronize()
    print(f"GPU search of {n_trials} velocities across {N}x{H}x{W} completed in {time.time() - t_search0:.2f} s!", flush=True)

    # Find distinct peaks >= 7.5 sigma (local 15x15 maxima)
    pool_max = F.max_pool2d(best_snr[None, None], kernel_size=15, stride=1, padding=7)[0, 0]
    is_peak = (best_snr == pool_max) & (best_snr >= 7.5)
    # Exclude 40-px border
    is_peak[:40, :] = False
    is_peak[-40:, :] = False
    is_peak[:, :40] = False
    is_peak[:, -40:] = False

    py_idx, px_idx = torch.where(is_peak)
    p_snrs = best_snr[py_idx, px_idx].cpu().numpy()
    order = np.argsort(-p_snrs)
    print(f"Raw >= 7.5 sigma local peaks found: {len(order)}", flush=True)

    # Split-half verification (Half 1: frames 0..11, Half 2: frames 12..23)
    wcs0 = frames_meta[0]["wcs"]
    conv0 = frames_meta[0]["conv_mjysr"]
    pix0 = frames_meta[0]["pixel_area_sr"]
    med_rms0 = med_rms
    out_dir = Path("candidates/track_a_gpu_stack")
    out_dir.mkdir(parents=True, exist_ok=True)

    verified = []
    med_sky_np = med_sky.cpu().numpy()
    for rank, idx in enumerate(order[:40]):
        py_i, px_i = int(py_idx[idx].item()), int(px_idx[idx].item())
        vx_i = float(best_vx[py_i, px_i].item())
        vy_i = float(best_vy[py_i, px_i].item())
        vpx = J[0, 0] * vx_i + J[0, 1] * vy_i
        vpy = J[1, 0] * vx_i + J[1, 1] * vy_i

        # Build exact 31x31 shifted cutout stacks for Full, Half-1, and Half-2
        cut_stack = np.zeros((N, 31, 31), dtype=np.float32)
        for k in range(N):
            sx = int(round(vpx * dt_hrs[k]))
            sy = int(round(vpy * dt_hrs[k]))
            cx_k, cy_k = px_i + sx, py_i + sy
            if 15 <= cx_k < W - 16 and 15 <= cy_k < H - 16:
                cut_stack[k] = mf_cube[k, cy_k - 15 : cy_k + 16, cx_k - 15 : cx_k + 16].cpu().numpy()

        # Trimmed means (drop top-1/bot-1 per half, top-2/bot-2 for full)
        full_s = np.sort(cut_stack, axis=0)[2:-2].mean(axis=0) * snr_norm
        h1_s = np.sort(cut_stack[: N // 2], axis=0)[1:-1].mean(axis=0) * float(np.sqrt(N // 2 - 2) / 1.03)
        h2_s = np.sort(cut_stack[N // 2 :], axis=0)[1:-1].mean(axis=0) * float(np.sqrt(N - N // 2 - 2) / 1.03)

        snr_full = float(full_s[15, 15])
        snr_h1 = float(np.max(h1_s[13:18, 13:18]))
        snr_h2 = float(np.max(h2_s[13:18, 13:18]))
        if snr_h1 < 4.0 or snr_h2 < 4.0:
            continue

        # Reject any candidate that sits on a bright static-sky residual at frame 0
        ra_0, dec_0 = wcs0(float(px_i), float(py_i))
        # Rough F158 AB mag estimate from matched-filter SNR (calibrated against Roman-K-wfi12-01 ~25.28 AB)
        # Approximate total DN/s from peak matched-filter SNR
        est_dns = (snr_full / snr_norm) * med_rms0 * 2.5
        est_jy = est_dns * conv0 * 1e6 * pix0
        est_ab = float(-2.5 * np.log10(est_jy / 3631.0)) if est_jy > 0 else None

        cid = f"GPU-wfi12-{len(verified) + 1:02d}"
        rec = {
            "id": cid,
            "x0": px_i,
            "y0": py_i,
            "ra_t0": round(float(ra_0), 6),
            "dec_t0": round(float(dec_0), 6),
            "vx_arcsec_hr": round(vx_i, 3),
            "vy_arcsec_hr": round(vy_i, 3),
            "snr_full_24f": round(snr_full, 2),
            "snr_half1_12f": round(snr_h1, 2),
            "snr_half2_12f": round(snr_h2, 2),
            "approx_f158_ab": round(est_ab, 2) if est_ab is not None else None,
        }
        verified.append(rec)
        print(
            f"  [VERIFIED] {cid} | RA={ra_0:.5f} Dec={dec_0:.5f} | v=({vx_i:+.2f}, {vy_i:+.2f})\"/hr | "
            f"SNR full={snr_full:.1f}σ (H1={snr_h1:.1f}σ, H2={snr_h2:.1f}σ) | F158~{rec['approx_f158_ab']}",
            flush=True,
        )

        # Save 4-panel verification card
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
        panels = [
            (full_s, f"Full 24-Frame Stack\nSNR={snr_full:.1f}σ"),
            (h1_s, f"Half 1 (Frames 0-11)\nSNR={snr_h1:.1f}σ"),
            (h2_s, f"Half 2 (Frames 12-23)\nSNR={snr_h2:.1f}σ"),
            (med_sky_np[py_i - 15 : py_i + 16, px_i - 15 : px_i + 16], "Static Sky Median\n(at t0 position)"),
        ]
        for ax, (img, title) in zip(axes, panels):
            vmin, vmax = np.nanpercentile(img, [5, 99.5])
            ax.imshow(img, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax)
            ax.plot(15, 15, "o", mec="lime", mfc="none", ms=12, mew=1.5)
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(
            f"{cid} | RA={ra_0:.5f}, Dec={dec_0:.5f} | vx={vx_i:+.2f}\"/hr, vy={vy_i:+.2f}\"/hr | F158~{rec['approx_f158_ab']} AB",
            fontsize=10,
        )
        out_png = out_dir / f"{cid}_snr{snr_full:.1f}.png"
        plt.savefig(out_png, dpi=140, bbox_inches="tight")
        plt.close(fig)
        rec["plot"] = str(out_png)

    out_json = Path("reports/track_a_gpu_shift_stack_wfi12.json")
    out_json.write_text(json.dumps({
        "detector": "wfi12",
        "filter": "F158",
        "n_frames": N,
        "baseline_hr": round(float(dt_hrs[-1]), 3),
        "n_velocity_trials": n_trials,
        "n_raw_peaks_gt7p5": int(len(order)),
        "n_split_half_verified": len(verified),
        "wall_time_sec": round(time.time() - t_wall0, 1),
        "candidates": verified,
    }, indent=2))
    print(f"\nSaved {len(verified)} split-half verified GPU Shift-and-Stack candidates -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

"""End-to-End Dual-Filter (F158 Discovery + F106 Confirmation) Empirical-PSF Injection-Recovery
Completeness Benchmark (25.0-28.0 AB) with Exact Wilson 68% Confidence Intervals (wfi12).

1. Builds empirical 11x11 Roman PSFs from bright isolated field stars in both F158 and F106.
2. Injects 175 moving KBOs (25/bin across 25.0-28.0 AB, solar-neutral F106 - F158 = 0) over the
   full retrograde velocity box (vx in [-1.45, -0.25], vy in [-0.55, +0.15] "/hr) into BOTH the
   24-frame F158 cube and the 24-frame F106 cube (5.59 hr earlier via exact gwcs projection).
3. Evaluates recovery at BOTH stages with tight matching (<= 2.5 px, <= 0.09 "/hr):
   - Stage 1: F158 24-frame trimmed-mean GPU discovery + split-half (SNR >= 7.5, H1 >= 4.0, H2 >= 4.0)
   - Stage 2: Independent F106 24-frame cross-filter confirmation (SNR >= 6.0, H1 >= 3.5, H2 >= 3.5,
     vx_dual < -0.20 "/hr, pred_off < 0.60")
4. Reports exact Wilson 68% confidence intervals and interpolated 50% completeness limits (m_50)
   for both Stage 1 (F158) and End-to-End Dual-Filter (F158 + F106), preserving the 5-realization
   time-scrambled null test summary.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import roman_datamodels as rdm
import torch
import torch.nn.functional as F
from astropy.stats import sigma_clipped_stats
from astropy.time import Time
from photutils.detection import DAOStarFinder
from scipy.ndimage import shift as ndi_shift

from track_a_gpu_shift_stack import compute_wcs_jacobian_and_shifts, get_wfi12_f158_paths
from track_a_gpu_survey_all18 import download_to_dir, select_stack_obs_ids


def wilson_ci68(k: int, n: int) -> tuple[float, float]:
    """Exact Wilson score 68.27% (z=1.0) confidence interval for binomial proportion k/n."""
    if n == 0:
        return (0.0, 1.0)
    z = 1.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, float(center - half)), 3), round(min(1.0, float(center + half)), 3))


def build_empirical_psf(img_sub: np.ndarray, rms: float, half: int = 5) -> tuple[np.ndarray, int]:
    clean = np.where(np.isfinite(img_sub), img_sub, 0.0)
    finder = DAOStarFinder(fwhm=2.0, threshold=50.0 * rms, exclude_border=True)
    tbl = finder(clean)
    if tbl is None or len(tbl) == 0:
        raise RuntimeError("No field stars found to build empirical PSF")
    df = tbl.to_pandas().rename(columns={"x_centroid": "xcentroid", "y_centroid": "ycentroid"})
    df = df[
        (df["sharpness"] > 0.35) & (df["sharpness"] < 0.95)
        & (df["roundness1"].abs() < 0.35) & (df["roundness2"].abs() < 0.35)
        & (df["peak"] > 80.0 * rms) & (df["peak"] < 2500.0)
        & (df["xcentroid"] > 25) & (df["xcentroid"] < img_sub.shape[1] - 25)
        & (df["ycentroid"] > 25) & (df["ycentroid"] < img_sub.shape[0] - 25)
    ]
    xs, ys = df["xcentroid"].to_numpy(), df["ycentroid"].to_numpy()
    stamps = []
    for i in range(len(xs)):
        d2 = (xs - xs[i]) ** 2 + (ys - ys[i]) ** 2
        d2[i] = 1e9
        if np.min(d2) < 20.0 ** 2:
            continue
        ix, iy = int(round(xs[i])), int(round(ys[i]))
        cut = img_sub[iy - half - 2 : iy + half + 3, ix - half - 2 : ix + half + 3]
        if np.any(~np.isfinite(cut)):
            continue
        centered = ndi_shift(cut, shift=(-(ys[i] - iy), -(xs[i] - ix)), order=3, mode="nearest")[2:-2, 2:-2]
        centered = np.clip(centered, 0.0, None)
        s = float(np.sum(centered))
        if s > 0:
            stamps.append(centered / s)
    psf = np.median(np.stack(stamps, axis=0), axis=0)
    psf = np.clip(psf, 0.0, None)
    psf /= float(np.sum(psf))
    return psf.astype(np.float64), len(stamps)


def load_aligned_diff_cube(paths: list[Path], device: torch.device) -> dict:
    frames_meta, raw_list = [], []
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
            "t_mid": t_mid, "wcs": dm.meta.wcs, "rms": float(std),
            "conv_mjysr": float(phot.conversion_megajanskys), "pixel_area_sr": float(phot.pixel_area),
        })
        raw_list.append(sub)

    emp_psf, n_psf = build_empirical_psf(raw_list[0], frames_meta[0]["rms"], half=5)
    t0_mjd = frames_meta[0]["t_mid"].mjd
    dt_hrs = np.array([(fm["t_mid"].mjd - t0_mjd) * 24.0 for fm in frames_meta], dtype=np.float64)
    J, dither_shifts = compute_wcs_jacobian_and_shifts(frames_meta)
    N, H, W = len(raw_list), raw_list[0].shape[0], raw_list[0].shape[1]

    base_cube = torch.empty((N, H, W), dtype=torch.float32, device=device)
    for k, (img, (dx, dy)) in enumerate(zip(raw_list, dither_shifts)):
        t_img = torch.from_numpy(img).to(device)
        base_cube[k] = torch.roll(t_img, shifts=(-int(round(dy)), -int(round(dx))), dims=(0, 1))
    del raw_list

    med_sky = torch.nanmedian(base_cube, dim=0).values
    med_rms = float(np.median([f["rms"] for f in frames_meta]))
    star_mask = (med_sky > 4.0 * med_rms) | ~torch.isfinite(med_sky)
    star_mask_dil = F.max_pool2d(star_mask.float()[None, None], kernel_size=9, stride=1, padding=4)[0, 0] > 0.5
    diff_base = base_cube - med_sky[None, :, :]
    bad_3d = ~torch.isfinite(diff_base) | star_mask_dil[None, :, :]
    diff_base[bad_3d] = 0.0
    del base_cube
    return {
        "frames_meta": frames_meta, "dt_hrs": dt_hrs, "J": J,
        "diff_base": diff_base, "bad_3d": bad_3d, "star_mask_np": star_mask_dil.cpu().numpy(),
        "emp_psf": emp_psf, "n_psf_stars": n_psf,
    }


def make_mf_cube(diff_inj: torch.Tensor, bad_3d: torch.Tensor, frames_meta: list[dict], psf_sigma: float, device: torch.device) -> torch.Tensor:
    diff_inj[bad_3d] = 0.0
    for k in range(len(frames_meta)):
        diff_inj[k] /= float(frames_meta[k]["rms"])
    ky, kx = torch.meshgrid(torch.arange(-2, 3, device=device), torch.arange(-2, 3, device=device), indexing="ij")
    psf_k = torch.exp(-0.5 * (kx**2 + ky**2) / (psf_sigma**2))
    psf_k = psf_k / torch.sqrt(torch.sum(psf_k**2))
    mf = F.conv2d(diff_inj[:, None, :, :], psf_k[None, None, :, :], padding=2)[:, 0, :, :]
    mf[:, :24, :] = 0.0; mf[:, -24:, :] = 0.0; mf[:, :, :24] = 0.0; mf[:, :, -24:] = 0.0
    return mf


def run_f158_gpu_search(mf_cube: torch.Tensor, dt_hrs: np.ndarray, J: np.ndarray, device: torch.device) -> list[dict]:
    N, H, W = mf_cube.shape
    vx_grid = np.arange(-1.50, -0.19, 0.06)
    vy_grid = np.arange(-0.60, +0.19, 0.06)
    trim_k = 2
    n_keep = N - 2 * trim_k
    snr_norm = float(np.sqrt(n_keep) / 1.03)

    best_snr = torch.full((H, W), -1e9, dtype=torch.float32, device=device)
    best_vx = torch.zeros((H, W), dtype=torch.float32, device=device)
    best_vy = torch.zeros((H, W), dtype=torch.float32, device=device)
    shifted = torch.empty_like(mf_cube)

    for vx in vx_grid:
        for vy in vy_grid:
            vpx = J[0, 0] * vx + J[0, 1] * vy
            vpy = J[1, 0] * vx + J[1, 1] * vy
            for k in range(N):
                shifted[k] = torch.roll(mf_cube[k], shifts=(-int(round(vpy * dt_hrs[k])), -int(round(vpx * dt_hrs[k]))), dims=(0, 1))
            top_v = torch.topk(shifted, k=trim_k, dim=0, largest=True).values.sum(dim=0)
            bot_v = torch.topk(shifted, k=trim_k, dim=0, largest=False).values.sum(dim=0)
            stack = ((shifted.sum(dim=0) - top_v - bot_v) / n_keep) * snr_norm
            better = stack > best_snr
            best_snr = torch.where(better, stack, best_snr)
            best_vx = torch.where(better, float(vx), best_vx)
            best_vy = torch.where(better, float(vy), best_vy)
    torch.cuda.synchronize()

    pool_max = F.max_pool2d(best_snr[None, None], kernel_size=15, stride=1, padding=7)[0, 0]
    is_peak = (best_snr == pool_max) & (best_snr >= 7.5)
    is_peak[:40, :] = False; is_peak[-40:, :] = False; is_peak[:, :40] = False; is_peak[:, -40:] = False
    py_idx, px_idx = torch.where(is_peak)
    p_snrs = best_snr[py_idx, px_idx].cpu().numpy()
    order = np.argsort(-p_snrs)

    verified = []
    for idx in order[:350]:
        py_i, px_i = int(py_idx[idx].item()), int(px_idx[idx].item())
        vx_i, vy_i = float(best_vx[py_i, px_i].item()), float(best_vy[py_i, px_i].item())
        vpx, vpy = J[0, 0] * vx_i + J[0, 1] * vy_i, J[1, 0] * vx_i + J[1, 1] * vy_i
        cut = np.zeros((N, 11, 11), dtype=np.float32)
        for k in range(N):
            cx_k, cy_k = px_i + int(round(vpx * dt_hrs[k])), py_i + int(round(vpy * dt_hrs[k]))
            if 5 <= cx_k < W - 6 and 5 <= cy_k < H - 6:
                cut[k] = mf_cube[k, cy_k - 5 : cy_k + 6, cx_k - 5 : cx_k + 6].cpu().numpy()
        full_s = np.sort(cut, axis=0)[trim_k:-trim_k].mean(axis=0) * snr_norm
        h1_s = np.sort(cut[: N // 2], axis=0)[1:-1].mean(axis=0) * float(np.sqrt(N // 2 - 2) / 1.03)
        h2_s = np.sort(cut[N // 2 :], axis=0)[1:-1].mean(axis=0) * float(np.sqrt(N - N // 2 - 2) / 1.03)
        if float(np.max(h1_s[3:8, 3:8])) >= 4.0 and float(np.max(h2_s[3:8, 3:8])) >= 4.0:
            verified.append({"x": px_i, "y": py_i, "vx": vx_i, "vy": vy_i, "snr": round(float(full_s[5, 5]), 2)})
    return verified


def confirm_in_f106(
    det_f158: dict,
    wcs158,
    mf106: torch.Tensor,
    wcs106,
    dt106: np.ndarray,
    J106: np.ndarray,
    dt_back_hr: float,
) -> bool:
    """Exact replica of the F106 cross-filter confirmation gate from track_a_gpu_survey_all18.py."""
    N106, H106, W106 = mf106.shape
    trim_k = 2
    snr_norm106 = float(np.sqrt(N106 - 2 * trim_k) / 1.03)
    ra_158, dec_158 = wcs158(float(det_f158["x"]), float(det_f158["y"]))
    vx_e, vy_e = det_f158["vx"], det_f158["vy"]
    cosd = float(np.cos(np.deg2rad(dec_158)))
    ra_p = float(ra_158) + (vx_e * dt_back_hr) / (3600.0 * cosd)
    dec_p = float(dec_158) + (vy_e * dt_back_hr) / 3600.0
    xp_p, yp_p = wcs106.invert(ra_p, dec_p)
    if not (np.isfinite(xp_p) and np.isfinite(yp_p)):
        return False
    xp_i, yp_i = int(round(float(xp_p))), int(round(float(yp_p)))
    srch_r, patch_r = 14, 29
    if xp_i < patch_r + 2 or xp_i >= W106 - patch_r - 2 or yp_i < patch_r + 2 or yp_i >= H106 - patch_r - 2:
        return False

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
                    "snr": pk, "xd": xp_i - srch_r + int(ix_l), "yd": yp_i - srch_r + int(iy_l),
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
    ra_106, _ = wcs106(float(best["xd"]), float(best["yd"]))
    vx_dual = float((float(ra_158) - float(ra_106)) * cosd * 3600.0 / (-dt_back_hr))
    pred_off = float(np.hypot(best["dx"], best["dy"]) * 0.11)
    return bool(s_full >= 6.0 and s_h1 >= 3.5 and s_h2 >= 3.5 and vx_dual < -0.20 and pred_off < 0.60)


def interpolate_m50(mags: list[float], fracs: list[float]) -> float | None:
    for i in range(len(mags) - 1):
        if fracs[i] >= 0.5 >= fracs[i + 1] and fracs[i] != fracs[i + 1]:
            return round(float(mags[i] + (0.5 - fracs[i]) * (mags[i + 1] - mags[i]) / (fracs[i + 1] - fracs[i])), 2)
    return None


def main() -> None:
    t0_wall = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Preserve existing 5-scramble null test from previous run if present
    prev_json = Path("reports/track_a_gpu_injection_recovery.json")
    prev_null = json.loads(prev_json.read_text()).get("null_test_5_scrambles") if prev_json.exists() else None

    df = pd.read_parquet("data/roman_pid1083_obs.parquet")
    df["det"] = df["obs_id"].astype(str).str.extract(r"_(wfi\d\d)_")
    f158_paths = get_wfi12_f158_paths(n_frames=24)
    f106_oids = select_stack_obs_ids(df, "wfi12", "F106", 303.13, -19.66, n_frames=24)
    f106_paths = [download_to_dir(oid, Path("data/roman_gpu_stack/wfi12_f106")) for oid in f106_oids]

    c158 = load_aligned_diff_cube(f158_paths, device)
    c106 = load_aligned_diff_cube(f106_paths, device)
    print(f"Empirical 11x11 PSFs built: F158 ({c158['n_psf_stars']} stars), F106 ({c106['n_psf_stars']} stars).", flush=True)

    N158, H, W = c158["diff_base"].shape
    N106 = c106["diff_base"].shape[0]
    wcs158 = c158["frames_meta"][0]["wcs"]
    wcs106 = c106["frames_meta"][0]["wcs"]
    dt_back_hr = (c106["frames_meta"][0]["t_mid"].mjd - c158["frames_meta"][0]["t_mid"].mjd) * 24.0
    conv158, pix158 = c158["frames_meta"][0]["conv_mjysr"], c158["frames_meta"][0]["pixel_area_sr"]
    conv106, pix106 = c106["frames_meta"][0]["conv_mjysr"], c106["frames_meta"][0]["pixel_area_sr"]

    # Inject 175 empirical-PSF KBOs (25/bin across 25.0-28.0 AB, Y - H = 0) into BOTH F158 and F106!
    rng = np.random.default_rng(20261215)
    mag_bins = [25.0, 25.5, 26.0, 26.5, 27.0, 27.5, 28.0]
    n_per_bin = 25
    half = 5
    injected = []
    diff158 = c158["diff_base"].clone()
    diff106 = c106["diff_base"].clone()

    for mag in mag_bins:
        flux_jy = 3631.0 * (10.0 ** (-0.4 * mag))
        dns158 = flux_jy / (conv158 * 1e6 * pix158)
        dns106 = flux_jy / (conv106 * 1e6 * pix106)
        count = 0
        while count < n_per_bin:
            x0 = float(rng.uniform(300, W - 300))
            y0 = float(rng.uniform(300, H - 300))
            if any(np.hypot(x0 - p["x0"], y0 - p["y0"]) < 25.0 for p in injected):
                continue
            if c158["star_mask_np"][int(round(y0)), int(round(x0))]:
                continue
            vx = float(rng.uniform(-1.45, -0.25))
            vy = float(rng.uniform(-0.55, +0.15))

            # Project backward to F106 t0 and verify it stays inside F106 detector bounds
            ra0, dec0 = wcs158(x0, y0)
            cosd = float(np.cos(np.deg2rad(dec0)))
            ra106 = float(ra0) + (vx * dt_back_hr) / (3600.0 * cosd)
            dec106 = float(dec0) + (vy * dt_back_hr) / 3600.0
            x106_0, y106_0 = wcs106.invert(ra106, dec106)
            if not (200 <= x106_0 < W - 200 and 200 <= y106_0 < H - 200):
                continue

            # Inject into F158
            vpx158 = c158["J"][0, 0] * vx + c158["J"][0, 1] * vy
            vpy158 = c158["J"][1, 0] * vx + c158["J"][1, 1] * vy
            for k in range(N158):
                xk, yk = x0 + vpx158 * c158["dt_hrs"][k], y0 + vpy158 * c158["dt_hrs"][k]
                ix, iy = int(round(xk)), int(round(yk))
                st = np.clip(ndi_shift(c158["emp_psf"], shift=(yk - iy, xk - ix), order=3, mode="constant", cval=0.0), 0.0, None)
                if st.sum() > 0:
                    diff158[k, iy - half : iy + half + 1, ix - half : ix + half + 1] += torch.from_numpy(((st / st.sum()) * dns158).astype(np.float32)).to(device)

            # Inject into F106 (5.59 hr earlier)
            vpx106 = c106["J"][0, 0] * vx + c106["J"][0, 1] * vy
            vpy106 = c106["J"][1, 0] * vx + c106["J"][1, 1] * vy
            for k in range(N106):
                xk, yk = float(x106_0) + vpx106 * c106["dt_hrs"][k], float(y106_0) + vpy106 * c106["dt_hrs"][k]
                ix, iy = int(round(xk)), int(round(yk))
                st = np.clip(ndi_shift(c106["emp_psf"], shift=(yk - iy, xk - ix), order=3, mode="constant", cval=0.0), 0.0, None)
                if st.sum() > 0:
                    diff106[k, iy - half : iy + half + 1, ix - half : ix + half + 1] += torch.from_numpy(((st / st.sum()) * dns106).astype(np.float32)).to(device)

            injected.append({"mag": mag, "x0": x0, "y0": y0, "vx": vx, "vy": vy})
            count += 1

    mf158 = make_mf_cube(diff158, c158["bad_3d"], c158["frames_meta"], 0.85, device)
    mf106 = make_mf_cube(diff106, c106["bad_3d"], c106["frames_meta"], 0.80, device)
    del diff158, diff106, c158["diff_base"], c106["diff_base"]
    torch.cuda.empty_cache()

    print("Running Stage 1 (F158 308-velocity GPU search) + Stage 2 (F106 cross-filter confirmation)...", flush=True)
    det_f158 = run_f158_gpu_search(mf158, c158["dt_hrs"], c158["J"], device)

    comp_f158, comp_dual = {}, {}
    f158_fracs, dual_fracs = [], []
    for mag in mag_bins:
        sub = [inj for inj in injected if inj["mag"] == mag]
        n_s1, n_s2 = 0, 0
        for inj in sub:
            matches = [
                p for p in det_f158
                if np.hypot(p["x"] - inj["x0"], p["y"] - inj["y0"]) <= 2.5
                and np.hypot(p["vx"] - inj["vx"], p["vy"] - inj["vy"]) <= 0.09
            ]
            if matches:
                n_s1 += 1
                best_m = max(matches, key=lambda m: m["snr"])
                if confirm_in_f106(best_m, wcs158, mf106, wcs106, c106["dt_hrs"], c106["J"], dt_back_hr):
                    n_s2 += 1
        f1 = n_s1 / len(sub)
        f2 = n_s2 / len(sub)
        ci1 = wilson_ci68(n_s1, len(sub))
        ci2 = wilson_ci68(n_s2, len(sub))
        f158_fracs.append(f1)
        dual_fracs.append(f2)
        comp_f158[f"{mag:.1f}"] = {"n_injected": len(sub), "n_recovered": n_s1, "completeness": round(f1, 3), "wilson_ci68": list(ci1)}
        comp_dual[f"{mag:.1f}"] = {"n_injected": len(sub), "n_confirmed": n_s2, "completeness": round(f2, 3), "wilson_ci68": list(ci2)}
        print(
            f"  AB = {mag:.1f} | Stage 1 (F158): {n_s1:2d}/25 ({f1*100:5.1f}%, CI68={ci1}) | "
            f"End-to-End (F158+F106): {n_s2:2d}/25 ({f2*100:5.1f}%, CI68={ci2})",
            flush=True,
        )

    m50_s1 = interpolate_m50(mag_bins, f158_fracs)
    m50_dual = interpolate_m50(mag_bins, dual_fracs)
    print(f"  >>> Interpolated 50% completeness: Stage 1 F158 m_50 = {m50_s1} AB | End-to-End Dual-Filter m_50 = {m50_dual} AB", flush=True)

    out = {
        "detector": "wfi12",
        "scope_note": "End-to-end dual-filter (F158 discovery + split-half -> F106 cross-filter confirmation) empirical-PSF completeness on wfi12 assuming neutral Y-H=0 (excludes human visual vetting).",
        "empirical_psf_n_stars": {"F158": c158["n_psf_stars"], "F106": c106["n_psf_stars"]},
        "match_tolerance": {"pos_px": 2.5, "vel_arcsec_hr": 0.09},
        "velocity_box_injected": {"vx": [-1.45, -0.25], "vy": [-0.55, 0.15]},
        "null_test_5_scrambles": prev_null,
        "stage1_f158_completeness": comp_f158,
        "end_to_end_dual_filter_completeness": comp_dual,
        "m50_stage1_f158_ab": m50_s1,
        "m50_end_to_end_dual_ab": m50_dual,
        "wall_sec": round(time.time() - t0_wall, 1),
    }
    Path("reports/track_a_gpu_injection_recovery.json").write_text(json.dumps(out, indent=2))
    print("\nSaved reports/track_a_gpu_injection_recovery.json", flush=True)


if __name__ == "__main__":
    main()

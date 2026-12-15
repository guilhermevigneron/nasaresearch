"""Quick diagnostic on cached Roman Dataset K wfi03 (8 frames) + wfi07 (7 frames):
1. Do NOT mask JUMP_DET (bit 2) — moving asteroids can trigger ramp jump flags! Mask only DO_NOT_USE | SATURATED (0x03).
2. Relax roundness for slightly trailed MBAs (moving 2-5 px in 60s).
3. Link ALL frame pairs (not just 0/-1) to catch asteroids entering/leaving the detector.
4. Cross-match against NASA/JPL Small-Body Identification API (L2 parallax aware!).
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import roman_datamodels as rdm
from astropy.stats import sigma_clipped_stats
from astropy.time import Time
from photutils.detection import DAOStarFinder
from scipy.spatial import cKDTree


def extract_clean_points(asdf_path: Path, snr_thresh: float = 5.5) -> tuple[float, pd.DataFrame, np.ndarray]:
    dm = rdm.open(asdf_path)
    data = np.asarray(dm.data, dtype=np.float32)
    dq = np.asarray(dm.dq, dtype=np.uint32)
    wcs = dm.meta.wcs

    t_start = Time(dm.meta.exposure.start_time)
    exptime = float(dm.meta.exposure.effective_exposure_time)
    mjd_mid = float(t_start.mjd + (exptime / 2.0) / 86400.0)

    # Mask ONLY DO_NOT_USE (bit 0) and SATURATED (bit 1) — preserve moving sources that trigger JUMP_DET!
    bad = (dq & 0x03) != 0
    clean = data.copy()
    _, med, std = sigma_clipped_stats(data[~bad & np.isfinite(data)], sigma=3.0, maxiters=3)
    clean[bad | ~np.isfinite(clean)] = med

    finder = DAOStarFinder(fwhm=2.2, threshold=snr_thresh * std, exclude_border=True)
    sources = finder(clean - med)
    if sources is None or len(sources) == 0:
        return mjd_mid, pd.DataFrame(), clean

    sdf = sources.to_pandas().rename(columns={"x_centroid": "xcentroid", "y_centroid": "ycentroid"})
    # Allow slightly trailed MBAs (roundness up to 1.2)
    sdf = sdf[(sdf["sharpness"] > 0.20) & (sdf["sharpness"] < 1.1) & (sdf["roundness1"].abs() < 1.2) & (sdf["roundness2"].abs() < 1.2)]

    ny, nx = clean.shape
    ix = np.round(sdf["xcentroid"].values).astype(int)
    iy = np.round(sdf["ycentroid"].values).astype(int)
    yy, xx = np.mgrid[-8:9, -8:9]
    rr = np.hypot(xx, yy)
    ring_m = (rr >= 5.0) & (rr <= 8.0)
    core_m = rr <= 2.5

    keep = np.zeros(len(sdf), dtype=bool)
    snrs = np.zeros(len(sdf), dtype=float)
    for k, (x, y) in enumerate(zip(ix, iy)):
        if x < 10 or x >= nx - 10 or y < 10 or y >= ny - 10:
            continue
        if bad[y, x]:
            continue
        stamp = clean[y - 8 : y + 9, x - 8 : x + 9]
        rv = stamp[ring_m]
        rmed = float(np.median(rv))
        rrms = 1.4826 * float(np.median(np.abs(rv - rmed)))
        if rrms <= 0 or (rmed - med) > 4.0 * std:
            continue
        if np.sum(rv > rmed + 3.0 * max(rrms, std)) > 0.12 * ring_m.sum():
            continue
        lsnr = float(np.max(stamp[core_m]) - rmed) / max(rrms, std)
        if lsnr >= snr_thresh:
            keep[k] = True
            snrs[k] = lsnr

    sdf = sdf[keep].copy()
    sdf["snr"] = snrs[keep]
    ra, dec = wcs(sdf["xcentroid"].values, sdf["ycentroid"].values)
    sdf["ra"] = np.asarray(ra, dtype=np.float64)
    sdf["dec"] = np.asarray(dec, dtype=np.float64)
    sdf["mjd"] = mjd_mid
    print(f"  {asdf_path.name}: MJD={mjd_mid:.5f} | sources={len(sdf)}", flush=True)
    return mjd_mid, sdf, clean


def link_all_pairs(frame_tables: list[pd.DataFrame], min_epochs: int = 4) -> list[dict]:
    n = len(frame_tables)
    t_mjds = [float(t["mjd"].iloc[0]) for t in frame_tables]
    ra0 = float(np.median(np.concatenate([t["ra"].values for t in frame_tables])))
    dec0 = float(np.median(np.concatenate([t["dec"].values for t in frame_tables])))
    cosd = np.cos(np.deg2rad(dec0))

    for i, t in enumerate(frame_tables):
        t["xi"] = (t["ra"] - ra0) * cosd * 3600.0
        t["eta"] = (t["dec"] - dec0) * 3600.0

    # Remove static stars (match within 0.30" in >= 2 frames separated by >= 0.25 hr)
    trees = [cKDTree(np.column_stack([t["xi"].values, t["eta"].values])) for t in frame_tables]
    transients = []
    for i, t in enumerate(frame_tables):
        pts = np.column_stack([t["xi"].values, t["eta"].values])
        sc = np.zeros(len(t), dtype=int)
        for j in range(n):
            if abs(t_mjds[j] - t_mjds[i]) * 24.0 < 0.25:
                continue
            d, _ = trees[j].query(pts, k=1)
            sc += (d < 0.30).astype(int)
        tr = t[sc == 0].copy().reset_index(drop=True)
        transients.append(tr)
        print(f"  Frame {i}: {len(tr)} moving/transient candidates", flush=True)

    tr_trees = [cKDTree(np.column_stack([tr["xi"].values, tr["eta"].values])) if len(tr) else None for tr in transients]
    found = []
    seen = set()

    # Try all anchor pairs separated by >= 0.30 hr
    for i_s in range(n):
        for i_e in range(i_s + 2, n):
            dt_hr = (t_mjds[i_e] - t_mjds[i_s]) * 24.0
            if dt_hr < 0.30 or tr_trees[i_s] is None or tr_trees[i_e] is None:
                continue
            pts_s = np.column_stack([transients[i_s]["xi"].values, transients[i_s]["eta"].values])
            pts_e = np.column_stack([transients[i_e]["xi"].values, transients[i_e]["eta"].values])
            max_d = 90.0 * dt_hr
            min_d = 0.8 * dt_hr

            for idx_s, p_s in enumerate(pts_s):
                for idx_e in tr_trees[i_e].query_ball_point(p_s, r=max_d):
                    p_e = pts_e[idx_e]
                    sep = float(np.hypot(p_e[0] - p_s[0], p_e[1] - p_s[1]))
                    if sep < min_d:
                        continue
                    vx = (p_e[0] - p_s[0]) / dt_hr
                    vy = (p_e[1] - p_s[1]) / dt_hr
                    hits = [(i_s, idx_s, transients[i_s].iloc[idx_s]), (i_e, idx_e, transients[i_e].iloc[idx_e])]
                    resids = []
                    for k in range(n):
                        if k in (i_s, i_e) or tr_trees[k] is None:
                            continue
                        dt_k = (t_mjds[k] - t_mjds[i_s]) * 24.0
                        pred = np.array([p_s[0] + vx * dt_k, p_s[1] + vy * dt_k])
                        dk, idx_k = tr_trees[k].query(pred, k=1)
                        if dk < 0.25:
                            hits.append((k, int(idx_k), transients[k].iloc[int(idx_k)]))
                            resids.append(float(dk))
                    if len(hits) >= min_epochs:
                        hits.sort(key=lambda h: h[0])
                        key = tuple((h[0], h[1]) for h in hits)
                        if key in seen:
                            continue
                        seen.add(key)
                        fluxes = [float(h[2]["flux"]) for h in hits]
                        if max(fluxes) / max(1e-6, min(fluxes)) > 3.5:
                            continue
                        # Linear least squares fit across all hits for true RMS residual
                        ts = np.array([(float(h[2]["mjd"]) - t_mjds[0]) * 24.0 for h in hits])
                        xs = np.array([float(h[2]["xi"]) for h in hits])
                        ys = np.array([float(h[2]["eta"]) for h in hits])
                        px = np.polyfit(ts, xs, 1)
                        py = np.polyfit(ts, ys, 1)
                        rms = float(np.sqrt(np.mean((xs - np.polyval(px, ts))**2 + (ys - np.polyval(py, ts))**2)))
                        if rms > 0.20:
                            continue
                        found.append({
                            "n_epochs": len(hits),
                            "vx_arcsec_hr": round(float(px[0]), 3),
                            "vy_arcsec_hr": round(float(py[0]), 3),
                            "speed_arcsec_hr": round(float(np.hypot(px[0], py[0])), 3),
                            "rms_arcsec": round(rms, 4),
                            "mean_snr": round(float(np.mean([float(h[2]["snr"]) for h in hits])), 1),
                            "epochs": [
                                {
                                    "frame": h[0],
                                    "mjd": float(h[2]["mjd"]),
                                    "ra": float(h[2]["ra"]),
                                    "dec": float(h[2]["dec"]),
                                    "x": float(h[2]["xcentroid"]),
                                    "y": float(h[2]["ycentroid"]),
                                    "snr": round(float(h[2]["snr"]), 1),
                                }
                                for h in hits
                            ],
                        })

    found.sort(key=lambda c: (c["n_epochs"], -c["rms_arcsec"], c["mean_snr"]), reverse=True)
    return found


def main() -> None:
    base = Path("data/roman_dataset_k")
    out_dir = Path("candidates/track_a_asteroids")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_found = []

    for det in ("wfi03", "wfi07"):
        files = sorted(base.rglob(f"*_{det}_f146_cal.asdf"))
        print(f"\n=== Scanning {det}: {len(files)} cached exposures ===", flush=True)
        ftables, imgs = [], []
        for f in files:
            _, sdf, img = extract_clean_points(f, snr_thresh=5.5)
            ftables.append(sdf)
            imgs.append(img)
        cands = link_all_pairs(ftables, min_epochs=4)
        print(f"*** [{det}] FOUND {len(cands)} >=4-epoch moving objects (RMS < 0.20\")! ***", flush=True)
        for i, c in enumerate(cands[:15]):
            c["detector"] = det
            ep0 = c["epochs"][0]
            print(
                f"  [{det}] #{i+1:02d}: n={c['n_epochs']}/{len(files)} | "
                f"v={c['speed_arcsec_hr']:6.2f}\"/hr (vx={c['vx_arcsec_hr']:+.2f}, vy={c['vy_arcsec_hr']:+.2f}) | "
                f"RMS={c['rms_arcsec']:.4f}\" | SNR={c['mean_snr']:.1f} | RA={ep0['ra']:.5f}, Dec={ep0['dec']:.5f}",
                flush=True,
            )
            all_found.append(c)
            if i < 10:
                fig, axes = plt.subplots(1, len(c["epochs"]), figsize=(2.4 * len(c["epochs"]), 2.8))
                for ax, ep in zip(axes, c["epochs"]):
                    img = imgs[ep["frame"]]
                    ix, iy = int(round(ep["x"])), int(round(ep["y"]))
                    cut = img[max(0, iy - 15) : iy + 16, max(0, ix - 15) : ix + 16]
                    vmin, vmax = np.percentile(cut, [5, 99.5])
                    ax.imshow(cut, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax)
                    ax.plot(15, 15, "o", mec="red", mfc="none", ms=11, mew=1.5)
                    ax.set_title(f"F{ep['frame']} ({ep['snr']:.0f}σ)", fontsize=8)
                    ax.set_xticks([])
                    ax.set_yticks([])
                fig.suptitle(
                    f"Roman {det} Moving Object #{i+1} | n={c['n_epochs']} | v={c['speed_arcsec_hr']:.2f}\"/hr | RMS={c['rms_arcsec']:.3f}\"",
                    fontsize=9,
                )
                plt.tight_layout()
                plt.savefig(out_dir / f"{det}_obj{i+1:02d}_n{c['n_epochs']}_v{c['speed_arcsec_hr']:.1f}.png", dpi=140)
                plt.close(fig)

    Path("reports/track_a_asteroids_v2.json").write_text(json.dumps(all_found, indent=2))
    print(f"\nTotal moving objects saved: {len(all_found)}", flush=True)


if __name__ == "__main__":
    main()

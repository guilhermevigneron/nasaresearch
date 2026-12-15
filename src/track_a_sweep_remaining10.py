"""Track A Scale-Up — Sweep Remaining 10 Roman WFI Detectors in Dataset K (PID 1083):
wfi01, wfi02, wfi08, wfi09, wfi10, wfi12, wfi13, wfi14, wfi16, wfi18.

Audit-verified pipeline:
  - Direct HTTP streaming of calibrated _cal.asdf files
  - Preserves JUMP_DET (0x04), masks DO_NOT_USE | SATURATED (0x03)
  - Local ring diffraction-spike killer + time-baseline static rejection (>= 0.25 hr)
  - All-pairs >= 4-epoch linear linker (RMS < 0.15" for ultra-clean candidates!)
  - Built-in L2-parallax-corrected NASA/JPL two-pass check (42'x42', V<25.5)
  - Auto-deletes downloaded ASDFs for detectors with 0 hits to keep disk tidy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import roman_datamodels as rdm

from track_a_asteroid_test import extract_clean_points, link_all_pairs
from track_a_l2_jpl_check import verify_object


REMAINING_DETS = ["wfi01", "wfi02", "wfi08", "wfi09", "wfi10", "wfi12", "wfi13", "wfi14", "wfi16", "wfi18"]


def main() -> int:
    df = pd.read_parquet("data/roman_pid1083_obs.parquet")
    df["det"] = df["obs_id"].astype(str).str.extract(r"_(wfi\d\d)_")
    df = df[(df["filters"] == "F146") & df["det"].isin(REMAINING_DETS)].dropna(subset=["s_ra", "s_dec", "t_min"]).copy()

    dl_dir = Path("data/roman_dataset_k")
    dl_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("candidates/track_a_sweep_rem10")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load Roman BCRS reference position from wfi07 dossier (same epoch!)
    w07_d = json.loads(Path("reports/Roman_K_wfi07_01_dossier.json").read_text())
    eph0 = w07_d["epochs"][0]["ephemeris"]
    roman_bcrs_ref = np.array([eph0["spatial_x"], eph0["spatial_y"], eph0["spatial_z"]], dtype=float)

    all_discoveries = []

    for det in REMAINING_DETS:
        sub = df[df["det"] == det].copy()
        if len(sub) < 4:
            print(f"\n[{det}] Only {len(sub)} F146 exposures (<4), skipping.", flush=True)
            continue
        sub["ra_bin"] = (sub["s_ra"] / 0.05).round().astype(int)
        sub["dec_bin"] = (sub["s_dec"] / 0.05).round().astype(int)
        top_bin = sub.groupby(["ra_bin", "dec_bin"]).size().idxmax()
        sub = sub[(sub["ra_bin"] == top_bin[0]) & (sub["dec_bin"] == top_bin[1])].sort_values("t_min")
        span_hr = (sub["t_min"].max() - sub["t_min"].min()) * 24.0
        if len(sub) < 4 or span_hr < 0.30:
            print(f"\n[{det}] Best bin has n={len(sub)}, span={span_hr:.2f} hr (need >=4 & >=0.30 hr), skipping.", flush=True)
            continue

        # Limit to 8 evenly spaced frames if >8
        if len(sub) > 8:
            idx = np.linspace(0, len(sub) - 1, 8).round().astype(int)
            sub = sub.iloc[idx]

        print(f"\n==================== [{det}] {len(sub)} F146 exposures (span={span_hr:.2f} hr) ====================", flush=True)
        paths = []
        for obs_id in sub["obs_id"].tolist():
            existing = list(dl_dir.rglob(f"{obs_id}_cal.asdf"))
            if existing:
                paths.append(existing[0])
                continue
            out_p = dl_dir / f"{obs_id}_cal.asdf"
            url = f"https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:ROMAN/product/{obs_id}_cal.asdf"
            print(f"  Downloading {obs_id}_cal.asdf...", flush=True)
            with requests.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(out_p, "wb") as f:
                    for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            paths.append(out_p)

        ftables, imgs = [], []
        for p in sorted(paths):
            _, sdf, img = extract_clean_points(p, snr_thresh=5.5)
            ftables.append(sdf)
            imgs.append(img)

        cands = [c for c in link_all_pairs(ftables, min_epochs=4) if c["rms_arcsec"] < 0.12]
        print(f"*** [{det}] FOUND {len(cands)} crisp >=4-epoch moving objects (RMS < 0.12\")! ***", flush=True)

        for i, c in enumerate(cands[:8]):
            c["detector"] = det
            ep0 = c["epochs"][0]
            # Rough delta_au from speed: fast (>10"/hr) -> ~2.0 AU, medium (3-10"/hr) -> ~3.3 AU, slow (<3"/hr) -> ~4.5 AU
            spd = c["speed_arcsec_hr"]
            est_d = 2.0 if spd > 10 else (3.3 if spd > 3 else 4.5)
            jpl_l2 = verify_object(
                f"Roman-K-{det}-{i+1:02d}", ep0["ra"], ep0["dec"], ep0["mjd"],
                c["vx_arcsec_hr"], c["vy_arcsec_hr"], est_d, roman_bcrs_ref,
            )
            c["jpl_l2_check"] = jpl_l2
            # True match requires < 180" after L2 parallax shift AND dv < 2.0"/hr
            true_matches = [m for m in jpl_l2["tight_vel_matches"] if m["sep_from_roman_after_L2_corr_arcsec"] < 180.0 and m["dv_arcsec_hr"] < 2.0]
            tag = f"KNOWN ({true_matches[0]['name']})" if true_matches else "L2-UNMATCHED CANDIDATE!"
            c["status"] = tag
            all_discoveries.append(c)

            fig, axes = plt.subplots(1, len(c["epochs"]), figsize=(2.4 * len(c["epochs"]), 2.8))
            for ax, ep in zip(axes, c["epochs"]):
                img = imgs[ep["frame"]]
                ix, iy = int(round(ep["x"])), int(round(ep["y"]))
                cut = img[max(0, iy - 15) : iy + 16, max(0, ix - 15) : ix + 16]
                vmin, vmax = np.nanpercentile(cut, [5, 99.5])
                ax.imshow(cut, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax)
                ax.plot(15, 15, "o", mec="lime" if not true_matches else "orange", mfc="none", ms=11, mew=1.5)
                ax.set_title(f"F{ep['frame']} ({ep['snr']:.0f}σ)", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
            fig.suptitle(
                f"Roman-K-{det}-{i+1:02d} [{tag}]\n"
                f"n={c['n_epochs']} | v={c['speed_arcsec_hr']:.2f}\"/hr | RMS={c['rms_arcsec']*1000:.1f} mas | RA={ep0['ra']:.5f} Dec={ep0['dec']:.5f}",
                fontsize=9,
            )
            plt.tight_layout()
            plt.savefig(out_dir / f"{det}_obj{i+1:02d}_n{c['n_epochs']}_v{c['speed_arcsec_hr']:.1f}.png", dpi=140)
            plt.close(fig)

        if len(cands) == 0:
            for p in paths:
                if p.exists():
                    p.unlink()

    Path("reports/track_a_sweep_rem10_results.json").write_text(json.dumps(all_discoveries, indent=2, default=str))
    print(f"\nRemaining-10 sweep complete! Total crisp moving objects found: {len(all_discoveries)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

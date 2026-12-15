"""Track A Scale-Up — Sweep 6 Additional Roman WFI Detectors in Dataset K (PID 1083):
wfi15, wfi11, wfi05, wfi17, wfi04, wfi06.

Uses our proven detector-physics configuration:
  - Mask only DO_NOT_USE | SATURATED (0x03), preserving JUMP_DET (0x04) moving asteroids!
  - Local ring diffraction-spike killer + relaxed roundness (<1.2) for trailed MBAs
  - Time-baseline static star rejection (>= 0.25 hr)
  - All-pairs linear tracklet linker (>= 4 epochs, RMS < 0.20")
  - Automatic NASA/JPL Small-Body Identification API two-pass novelty check!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astroquery.mast import Observations

from track_a_asteroid_test import extract_clean_points, link_all_pairs


TARGET_DETS = ["wfi15", "wfi11", "wfi05", "wfi17", "wfi04", "wfi06"]


def check_jpl_twopass(ra: float, dec: float, mjd: float, vx: float, vy: float) -> dict:
    c = SkyCoord(ra * u.deg, dec * u.deg)
    ra_s = c.ra.to_string(unit=u.hour, sep="-", pad=True, precision=0)
    dec_s = c.dec.to_string(unit=u.deg, sep="-", pad=True, alwayssign=True, precision=0)
    obs_iso = Time(mjd, format="mjd").iso[:19]
    try:
        r = requests.get(
            "https://ssd-api.jpl.nasa.gov/sb_ident.api",
            params={
                "obs-time": obs_iso,
                "fov-ra-center": ra_s,
                "fov-dec-center": dec_s,
                "fov-ra-hwidth": "0.18",
                "fov-dec-hwidth": "0.18",
                "mpc-code": "500",
                "vmag-lim": "24.0",
                "two-pass": "true",
                "req-elem": "false",
            },
            timeout=90,
        )
        d = r.json()
        rows = d.get("data_second_pass", [])
        vel_matches = [
            row[:9] for row in rows
            if abs(float(row[7]) - vx) < 4.0 and abs(float(row[8]) - vy) < 4.0
        ]
        return {"n_total_11arcmin": len(rows), "vel_matches": vel_matches}
    except Exception as exc:
        return {"error": str(exc)}


def main() -> int:
    df = pd.read_parquet("data/roman_pid1083_obs.parquet")
    df["det"] = df["obs_id"].astype(str).str.extract(r"_(wfi\d\d)_")
    df = df[(df["filters"] == "F146") & df["det"].isin(TARGET_DETS)].copy()

    dl_dir = Path("data/roman_dataset_k")
    dl_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("candidates/track_a_sweep6")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_discoveries = []

    for det in TARGET_DETS:
        sub = df[df["det"] == det].dropna(subset=["s_ra", "s_dec", "t_min"]).copy()
        if len(sub) < 4:
            continue
        sub["ra_bin"] = (sub["s_ra"] / 0.05).round().astype(int)
        sub["dec_bin"] = (sub["s_dec"] / 0.05).round().astype(int)
        top_bin = sub.groupby(["ra_bin", "dec_bin"]).size().idxmax()
        sub = sub[(sub["ra_bin"] == top_bin[0]) & (sub["dec_bin"] == top_bin[1])].sort_values("t_min")
        if len(sub) < 4:
            continue

        print(f"\n==================== [{det}] {len(sub)} F146 exposures ====================", flush=True)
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

        cands = link_all_pairs(ftables, min_epochs=4)
        print(f"*** [{det}] FOUND {len(cands)} >=4-epoch moving objects! ***", flush=True)

        for i, c in enumerate(cands[:10]):
            c["detector"] = det
            ep0 = c["epochs"][0]
            jpl = check_jpl_twopass(ep0["ra"], ep0["dec"], ep0["mjd"], c["vx_arcsec_hr"], c["vy_arcsec_hr"])
            c["jpl_check"] = jpl
            is_known = bool(jpl.get("vel_matches"))
            tag = f"KNOWN ({jpl['vel_matches'][0][0]})" if is_known else "CANDIDATE NEW!"
            print(
                f"  [{det}] #{i+1:02d} [{tag}] | n={c['n_epochs']}/{len(paths)} | "
                f"v={c['speed_arcsec_hr']:6.2f}\"/hr (vx={c['vx_arcsec_hr']:+.2f}, vy={c['vy_arcsec_hr']:+.2f}) | "
                f"RMS={c['rms_arcsec']:.4f}\" | SNR={c['mean_snr']:.1f} | RA={ep0['ra']:.5f}, Dec={ep0['dec']:.5f}",
                flush=True,
            )
            all_discoveries.append(c)

            fig, axes = plt.subplots(1, len(c["epochs"]), figsize=(2.4 * len(c["epochs"]), 2.8))
            for ax, ep in zip(axes, c["epochs"]):
                img = imgs[ep["frame"]]
                ix, iy = int(round(ep["x"])), int(round(ep["y"]))
                cut = img[max(0, iy - 15) : iy + 16, max(0, ix - 15) : ix + 16]
                vmin, vmax = np.nanpercentile(cut, [5, 99.5])
                ax.imshow(cut, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax)
                ax.plot(15, 15, "o", mec="red", mfc="none", ms=11, mew=1.5)
                ax.set_title(f"F{ep['frame']} ({ep['snr']:.0f}σ)", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
            fig.suptitle(
                f"Roman {det} #{i+1} [{tag}] | n={c['n_epochs']} | v={c['speed_arcsec_hr']:.2f}\"/hr | RMS={c['rms_arcsec']:.3f}\"",
                fontsize=9,
            )
            plt.tight_layout()
            plt.savefig(out_dir / f"{det}_obj{i+1:02d}_n{c['n_epochs']}_v{c['speed_arcsec_hr']:.1f}.png", dpi=140)
            plt.close(fig)

        # Clean up downloaded ASDFs for this detector if no hits, to keep disk tidy
        if len(cands) == 0:
            for p in paths:
                if p.exists():
                    p.unlink()

    Path("reports/track_a_sweep6_results.json").write_text(json.dumps(all_discoveries, indent=2, default=str))
    print(f"\nSweep complete! Total >=4-epoch moving objects found across 6 detectors: {len(all_discoveries)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

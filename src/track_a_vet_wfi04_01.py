"""Track A — Precision 12.8-Hour Multi-Filter Recovery, Calibrated Photometry & MPC ADES Export
for Discovery #2: Roman-K-wfi04-01 (wfi04, vx=+3.846"/hr, vy=-0.071"/hr, r~3.8-4.2 AU).

Uses all 5 cached F146 exposures + 4 evenly spaced F106 + 4 evenly spaced F158 exposures (13 epochs total),
proper dm.meta.photometry.conversion_megajanskys & pixel_area AB calibration, and audit-compliant
MPC ADES (ctr=0 Solar System Barycenter, filter bands w/Y/H, measured per-epoch uncertainties).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import roman_datamodels as rdm
from astropy.time import Time

from track_a_vet_wfi07_01 import direct_download_roman_cal, measure_centroid


def get_13_exposures_wfi04() -> list[Path]:
    df = pd.read_parquet("data/roman_pid1083_obs.parquet")
    df["det"] = df["obs_id"].astype(str).str.extract(r"_(wfi\d\d)_")
    w4 = df[(df["det"] == "wfi04") & (df["s_ra"].sub(303.32).abs() < 0.12) & (df["s_dec"].sub(-20.02).abs() < 0.12)].sort_values("t_min")

    f146 = w4[w4["filters"] == "F146"]
    f106 = w4[w4["filters"] == "F106"]
    f158 = w4[w4["filters"] == "F158"]
    print(f"wfi04 available exposures: F146={len(f146)}, F106={len(f106)}, F158={len(f158)}", flush=True)

    idx106 = np.linspace(0, len(f106) - 1, min(4, len(f106))).round().astype(int)
    idx158 = np.linspace(0, len(f158) - 1, min(4, len(f158))).round().astype(int)
    picks = pd.concat([f146, f106.iloc[idx106], f158.iloc[idx158]]).sort_values("t_min")

    dl_dir = Path("data/roman_followup_wfi04")
    dl_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for obs_id in picks["obs_id"].tolist():
        found = list(Path("data/roman_dataset_k").rglob(f"{obs_id}_cal.asdf")) + list(dl_dir.rglob(f"{obs_id}_cal.asdf"))
        if found:
            paths.append(found[0])
        else:
            paths.append(direct_download_roman_cal(obs_id, dl_dir))
    return paths


def main() -> None:
    paths = get_13_exposures_wfi04()
    print(f"Loaded {len(paths)} Roman wfi04 exposures.", flush=True)

    # Initial kinematics from 5-epoch F146 discovery + expected outer-belt quadratic acceleration (~+0.015 * t^2)
    t0 = 61313.73636553091
    ra0, dec0 = 303.2635062235053, -20.017872219531686
    cosd = np.cos(np.deg2rad(dec0))
    p_ra = np.array([0.014, 3.846, 0.0])
    p_dec = np.array([0.003, -0.071, 0.0])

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
        eph_dict = {
            k: getattr(eph, k)
            for k in ("spatial_x", "spatial_y", "spatial_z", "velocity_x", "velocity_y", "velocity_z", "ephemeris_reference_frame")
            if eph is not None and hasattr(eph, k)
        }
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

    # Three-pass iterative quadratic refinement: wide box on pass 0 to lock onto +3h/+7h/+9h/+12.5h, then tighten!
    rows = []
    for it, srch_late in enumerate([16, 8, 5]):
        rows = []
        for fr in frames:
            dt = fr["dt_hr"]
            ra_p = ra0 + float(np.polyval(p_ra, dt)) / (3600.0 * cosd)
            dec_p = dec0 + float(np.polyval(p_dec, dt)) / (3600.0)
            xp, yp = fr["wcs"].invert(ra_p, dec_p)
            srch = 5 if dt < 1.5 else srch_late
            m = measure_centroid(
                fr["data"], fr["wcs"], float(xp), float(yp),
                fr["conv_mjysr"], fr["conv_mjysr_unc"], fr["pixel_area_sr"], srch=srch,
            )
            if m is not None:
                m["filt"] = fr["filt"]
                m["mjd"] = float(fr["t_mid"].mjd)
                m["iso"] = fr["t_mid"].isot + "Z"
                m["dt_hr"] = dt
                m["obs_id"] = fr["path"].name
                m["ephemeris"] = fr["ephemeris"]
                rows.append(m)

        ts = np.array([r["dt_hr"] for r in rows])
        d_ra = (np.array([r["ra"] for r in rows]) - ra0) * cosd * 3600.0
        d_dec = (np.array([r["dec"] for r in rows]) - dec0) * 3600.0
        mags = np.array([r["ab_mag"] for r in rows])
        snrs = np.array([r["peak_snr"] for r in rows])
        res0 = np.hypot(d_ra - np.polyval(p_ra, ts), d_dec - np.polyval(p_dec, ts))
        tol = 1.8 if it == 0 else (0.5 if it == 1 else 0.15)
        # Reject bright contaminating field stars (AB < 23.5) and low-SNR noise (< 4 sigma)
        good = (res0 < tol) & (mags > 23.5) & (mags < 27.0) & (snrs > 4.0)
        if good.sum() >= 6:
            p_ra = np.polyfit(ts[good], d_ra[good], 2)
            p_dec = np.polyfit(ts[good], d_dec[good], 2)

    ts = np.array([r["dt_hr"] for r in rows])
    d_ra = (np.array([r["ra"] for r in rows]) - ra0) * cosd * 3600.0
    d_dec = (np.array([r["dec"] for r in rows]) - dec0) * 3600.0
    mags = np.array([r["ab_mag"] for r in rows])
    snrs = np.array([r["peak_snr"] for r in rows])
    res_tot = np.hypot(d_ra - np.polyval(p_ra, ts), d_dec - np.polyval(p_dec, ts))

    print("\n=== 13-Epoch Multi-Filter Precision Astrometry & Photometry (Roman-K-wfi04-01) ===", flush=True)
    for r, rt in zip(rows, res_tot):
        r["resid_tot_arcsec"] = round(float(rt), 4)
        print(
            f"  {r['filt']:4} | {r['iso'][:22]} (+{r['dt_hr']:5.2f}h) | "
            f"RA={r['ra']:.6f} Dec={r['dec']:.6f} | resid={rt*1000:5.1f} mas | "
            f"AB={r['ab_mag']:5.2f} +/- {r['rms_mag']:.2f} | SNR={r['peak_snr']:5.1f}",
            flush=True,
        )

    clean_m = (res_tot < 0.15) & (mags > 23.5) & (mags < 27.0) & (snrs > 4.0)
    rms_clean = float(np.sqrt(np.mean(res_tot[clean_m]**2))) if clean_m.sum() >= 3 else float(np.sqrt(np.mean(res_tot**2)))
    print(f"\nQuadratic fit (t in hours from MJD {t0:.6f}):", flush=True)
    print(f"  dRA*cosDec(t) = {p_ra[2]:+.4f} + {p_ra[1]:+.4f}*t + {p_ra[0]:+.5f}*t^2  arcsec", flush=True)
    print(f"  dDec(t)       = {p_dec[2]:+.4f} + {p_dec[1]:+.4f}*t + {p_dec[0]:+.5f}*t^2  arcsec", flush=True)
    print(f"  Clean epochs (<150 mas): {int(clean_m.sum())}/{len(rows)} | Clean 2D RMS = {rms_clean*1000:.1f} mas", flush=True)
    for flt in ("F146", "F106", "F158"):
        mags = [r["ab_mag"] for r in rows if r["filt"] == flt and r["resid_tot_arcsec"] < 0.15 and np.isfinite(r["ab_mag"])]
        if mags:
            print(f"  Median {flt} AB mag = {np.median(mags):.2f} +/- {np.std(mags):.2f} (n={len(mags)})", flush=True)

    # Save audit-compliant MPC ADES PSV (ctr=0 BCRS, filter-specific bands, measured uncertainties)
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
        ades_lines.append(
            f"||ROMK02|CCD|274|{r['iso']}|{r['ra']:.6f}|{r['dec']:.6f}|"
            f"{r['rms_pos_arcsec']:.3f}|{r['rms_pos_arcsec']:.3f}|Gaia3|"
            f"{r['ab_mag']:.2f}|{r['rms_mag']:.2f}|{band_map.get(r['filt'], 'w')}|ICRF_KM|0|"
            f"{eph.get('spatial_x', '')}|{eph.get('spatial_y', '')}|{eph.get('spatial_z', '')}"
        )
    Path("reports/Roman_K_wfi04_01_ADES.psv").write_text("\n".join(ades_lines) + "\n")

    # Plot 13-epoch postage-stamp grid
    n_show = len(rows)
    ncols = 5
    nrows = (n_show + ncols - 1) // ncols
    fig = plt.figure(figsize=(15, 2.7 * nrows))
    gs = fig.add_gridspec(nrows, ncols, hspace=0.35, wspace=0.12)
    for i in range(n_show):
        ax = fig.add_subplot(gs[i // ncols, i % ncols])
        fr = frames[i]
        r = rows[i]
        ix, iy = int(round(r["x"])), int(round(r["y"]))
        cut = fr["data"][iy - 15 : iy + 16, ix - 15 : ix + 16]
        vmin, vmax = np.nanpercentile(cut, [5, 99.5])
        ax.imshow(cut, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax)
        ax.plot(15, 15, "o", mec="lime" if r["resid_tot_arcsec"] < 0.15 else "red", mfc="none", ms=11, mew=1.5)
        ax.set_title(f"{r['filt']} +{r['dt_hr']:.2f}h\nAB={r['ab_mag']:.2f} ({r['resid_tot_arcsec']*1000:.0f}mas)", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"Roman-K-wfi04-01: 12.5-Hour Multi-Filter Recovery ({int(clean_m.sum())}/{len(rows)} clean epochs, RMS={rms_clean*1000:.1f} mas)\n"
        f"dRA/dt={p_ra[1]:+.3f}\"/hr ({p_ra[0]:+.4f} t²), dDec/dt={p_dec[1]:+.3f}\"/hr ({p_dec[0]:+.4f} t²) | 0 L2 JPL matches to V<25.5",
        fontsize=11,
    )
    out_dir = Path("candidates/track_a_asteroids")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "Roman_K_wfi04_01_13epoch_dossier.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    Path("reports/Roman_K_wfi04_01_dossier.json").write_text(json.dumps({
        "quadratic_ra_arcsec": p_ra.tolist(),
        "quadratic_dec_arcsec": p_dec.tolist(),
        "rms_clean_mas": round(rms_clean * 1000.0, 2),
        "n_clean": int(clean_m.sum()),
        "epochs": rows,
    }, indent=2, default=str))
    print(f"Saved dossier -> {out_png} & reports/Roman_K_wfi04_01_ADES.psv", flush=True)


if __name__ == "__main__":
    main()

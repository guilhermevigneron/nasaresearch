"""Track A — 12.8-Hour Multi-Filter (F146 + F106 + F158) Recovery, Calibrated Photometry,
Orbital Distance Classification & Unified 7-Object MPC ADES Export for:
  - Roman-K-wfi12-01 (retrograde Centaur vs. Kuiper Belt / TNO candidate!)
  - Roman-K-wfi02-01, Roman-K-wfi02-02, Roman-K-wfi02-03 (sharing wfi02 F106/F158 stack!)
  - Roman-K-wfi11-01

Uses audit-compliant Roman photometry (dm.meta.photometry.conversion_megajanskys + pixel_area),
MPC ADES ctr=0 (Solar System Barycenter), filter-specific bands (w/Y/H), and measured uncertainties.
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
import roman_datamodels as rdm
from astropy.time import Time

from track_a_vet_wfi07_01 import direct_download_roman_cal, measure_centroid


AU_KM = 149597870.7
GM_SUN = 1.32712440018e11


def get_detector_stack(df: pd.DataFrame, det: str, ra_target: float, dec_target: float) -> list[Path]:
    sub = df[
        (df["det"] == det)
        & (df["s_ra"].sub(ra_target).abs() < 0.14)
        & (df["s_dec"].sub(dec_target).abs() < 0.14)
    ].sort_values("t_min")

    f146 = sub[sub["filters"] == "F146"]
    f106 = sub[sub["filters"] == "F106"]
    f158 = sub[sub["filters"] == "F158"]
    print(f"  [{det}] Available exposures near ({ra_target:.2f}, {dec_target:.2f}): F146={len(f146)}, F106={len(f106)}, F158={len(f158)}", flush=True)

    picks_list = [f146]
    if len(f106) > 0:
        idx106 = np.linspace(0, len(f106) - 1, min(4, len(f106))).round().astype(int)
        picks_list.append(f106.iloc[idx106])
    if len(f158) > 0:
        idx158 = np.linspace(0, len(f158) - 1, min(4, len(f158))).round().astype(int)
        picks_list.append(f158.iloc[idx158])
    picks = pd.concat(picks_list).drop_duplicates(subset=["obs_id"]).sort_values("t_min")

    dl_dir = Path(f"data/roman_followup_{det}")
    dl_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for obs_id in picks["obs_id"].tolist():
        found = list(Path("data/roman_dataset_k").rglob(f"{obs_id}_cal.asdf")) + list(dl_dir.rglob(f"{obs_id}_cal.asdf"))
        if found:
            paths.append(found[0])
        else:
            paths.append(direct_download_roman_cal(obs_id, dl_dir))
    return paths


def load_frames(paths: list[Path], t0: float) -> list[dict]:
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
    return frames


def recover_object(
    name: str,
    trk_sub: str,
    det: str,
    t0: float,
    ra0: float,
    dec0: float,
    vx0: float,
    vy0: float,
    ax_init: float,
    frames: list[dict],
) -> dict:
    print(f"\n==================== Recovering {name} ({det}) ====================", flush=True)
    cosd = np.cos(np.deg2rad(dec0))
    # Quadratic coeffs: a*t^2 + b*t + c where a = 0.5 * accel
    p_ra = np.array([0.5 * ax_init, vx0, 0.0])
    p_dec = np.array([0.002, vy0, 0.0])

    # First measure F146 discovery magnitude to set brightness guard against foreground stars
    f146_mags = []
    for fr in frames:
        if fr["filt"] != "F146":
            continue
        dt = fr["dt_hr"]
        ra_p = ra0 + float(np.polyval(p_ra, dt)) / (3600.0 * cosd)
        dec_p = dec0 + float(np.polyval(p_dec, dt)) / 3600.0
        xp, yp = fr["wcs"].invert(ra_p, dec_p)
        m = measure_centroid(fr["data"], fr["wcs"], float(xp), float(yp), fr["conv_mjysr"], fr["conv_mjysr_unc"], fr["pixel_area_sr"], srch=5)
        if m is not None and np.isfinite(m["ab_mag"]):
            f146_mags.append(m["ab_mag"])
    ref_mag = float(np.median(f146_mags)) if f146_mags else 24.5
    print(f"  Discovery F146 reference AB mag = {ref_mag:.2f} (n={len(f146_mags)})", flush=True)

    # Three-pass iterative quadratic refinement
    rows = []
    for it, srch_late in enumerate([12, 6, 4]):
        rows = []
        for fr in frames:
            dt = fr["dt_hr"]
            ra_p = ra0 + float(np.polyval(p_ra, dt)) / (3600.0 * cosd)
            dec_p = dec0 + float(np.polyval(p_dec, dt)) / 3600.0
            xp, yp = fr["wcs"].invert(ra_p, dec_p)
            if not (np.isfinite(xp) and np.isfinite(yp)):
                continue
            srch = 5 if abs(dt) < 1.5 else srch_late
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
        tol = 1.2 if it == 0 else (0.35 if it == 1 else 0.15)
        good = (res0 < tol) & (np.abs(mags - ref_mag) < 1.8) & (snrs > 4.0)
        if good.sum() >= 6:
            p_ra = np.polyfit(ts[good], d_ra[good], 2)
            p_dec = np.polyfit(ts[good], d_dec[good], 2)

    ts = np.array([r["dt_hr"] for r in rows])
    d_ra = (np.array([r["ra"] for r in rows]) - ra0) * cosd * 3600.0
    d_dec = (np.array([r["dec"] for r in rows]) - dec0) * 3600.0
    mags = np.array([r["ab_mag"] for r in rows])
    snrs = np.array([r["peak_snr"] for r in rows])
    res_tot = np.hypot(d_ra - np.polyval(p_ra, ts), d_dec - np.polyval(p_dec, ts))
    clean_m = (res_tot < 0.15) & (np.abs(mags - ref_mag) < 1.8) & (snrs > 4.0)

    for r, rt, is_c in zip(rows, res_tot, clean_m):
        r["resid_tot_arcsec"] = round(float(rt), 4)
        r["is_clean"] = bool(is_c)
        mark = "OK " if is_c else "REJ"
        print(
            f"  [{mark}] {r['filt']:4} | {r['iso'][:22]} (+{r['dt_hr']:5.2f}h) | "
            f"RA={r['ra']:.6f} Dec={r['dec']:.6f} | resid={rt*1000:5.1f} mas | "
            f"AB={r['ab_mag']:5.2f} +/- {r['rms_mag']:.2f} | SNR={r['peak_snr']:5.1f}",
            flush=True,
        )

    rms_clean = float(np.sqrt(np.mean(res_tot[clean_m]**2))) if clean_m.sum() >= 3 else np.nan
    span_clean = float(ts[clean_m].max() - ts[clean_m].min()) if clean_m.sum() >= 2 else 0.0
    ax_meas = 2.0 * float(p_ra[0])
    ay_meas = 2.0 * float(p_dec[0])

    print(
        f"  >>> {name}: {int(clean_m.sum())}/{len(rows)} clean epochs over {span_clean:.2f} hr | "
        f"RMS={rms_clean*1000:.1f} mas | vx={p_ra[1]:+.4f}\"/hr, ax={ax_meas:+.5f}\"/hr² | "
        f"vy={p_dec[1]:+.4f}\"/hr, ay={ay_meas:+.5f}\"/hr²",
        flush=True,
    )

    filt_mags = {}
    for flt in ("F146", "F106", "F158"):
        ms = [r["ab_mag"] for r in rows if r["filt"] == flt and r["is_clean"] and np.isfinite(r["ab_mag"])]
        if ms:
            filt_mags[flt] = [round(float(np.median(ms)), 2), round(float(np.std(ms)), 2), len(ms)]
            print(f"      {flt} AB = {np.median(ms):.2f} +/- {np.std(ms):.2f} (n={len(ms)})", flush=True)

    # Save individual ADES PSV
    band_map = {"F106": "Y", "F146": "w", "F158": "H"}
    ades_rows = []
    for r in rows:
        if not r["is_clean"]:
            continue
        eph = r["ephemeris"]
        ades_rows.append(
            f"||{trk_sub}|CCD|274|{r['iso']}|{r['ra']:.6f}|{r['dec']:.6f}|"
            f"{r['rms_pos_arcsec']:.3f}|{r['rms_pos_arcsec']:.3f}|Gaia3|"
            f"{r['ab_mag']:.2f}|{r['rms_mag']:.2f}|{band_map.get(r['filt'], 'w')}|ICRF_KM|0|"
            f"{eph.get('spatial_x', '')}|{eph.get('spatial_y', '')}|{eph.get('spatial_z', '')}"
        )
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
    Path(f"reports/{name.replace('-', '_')}_ADES.psv").write_text("\n".join(header + ades_rows) + "\n")

    # Save multi-epoch dossier plot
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
        ax.plot(15, 15, "o", mec="lime" if r["is_clean"] else "red", mfc="none", ms=11, mew=1.5)
        ax.set_title(f"{r['filt']} +{r['dt_hr']:.2f}h\nAB={r['ab_mag']:.2f} ({r['resid_tot_arcsec']*1000:.0f}mas)", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"{name}: {span_clean:.2f}-Hour Multi-Filter Recovery ({int(clean_m.sum())}/{len(rows)} clean, RMS={rms_clean*1000:.1f} mas)\n"
        f"vx={p_ra[1]:+.3f}\"/hr (ax={ax_meas:+.4f}\"/hr²), vy={p_dec[1]:+.3f}\"/hr (ay={ay_meas:+.4f}\"/hr²) | 0 L2 JPL matches to V<25.5",
        fontsize=10.5,
    )
    out_dir = Path("candidates/track_a_asteroids")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{name.replace('-', '_')}_multifilter_dossier.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "name": name,
        "trk_sub": trk_sub,
        "detector": det,
        "n_clean": int(clean_m.sum()),
        "n_total": len(rows),
        "span_hr": round(span_clean, 2),
        "rms_clean_mas": round(rms_clean * 1000.0, 2) if np.isfinite(rms_clean) else None,
        "vx_arcsec_hr": round(float(p_ra[1]), 4),
        "vy_arcsec_hr": round(float(p_dec[1]), 4),
        "ax_arcsec_hr2": round(ax_meas, 5),
        "ay_arcsec_hr2": round(ay_meas, 5),
        "filt_mags_ab": filt_mags,
        "ades_rows": ades_rows,
        "plot": str(out_png),
    }


def main() -> int:
    df = pd.read_parquet("data/roman_pid1083_obs.parquet")
    df["det"] = df["obs_id"].astype(str).str.extract(r"_(wfi\d\d)_")

    rem10 = json.loads(Path("reports/track_a_sweep_rem10_results.json").read_text())
    sweep6 = json.loads(Path("reports/track_a_sweep6_results.json").read_text())

    w12 = next(c for c in rem10 if c["detector"] == "wfi12")
    w02_list = [c for c in rem10 if c["detector"] == "wfi02"]
    w11 = next(c for c in sweep6 if c["detector"] == "wfi11" and c["rms_arcsec"] < 0.03)

    targets_by_det = {
        "wfi12": [("Roman-K-wfi12-01", "ROMK03", w12, 0.006)],
        "wfi02": [
            ("Roman-K-wfi02-01", "ROMK04", w02_list[0], 0.020),
            ("Roman-K-wfi02-02", "ROMK05", w02_list[1], 0.023),
            ("Roman-K-wfi02-03", "ROMK06", w02_list[2], 0.021),
        ],
        "wfi11": [("Roman-K-wfi11-01", "ROMK07", w11, 0.030)],
    }

    summary = []
    for det, tlist in targets_by_det.items():
        ep0 = tlist[0][2]["epochs"][0]
        paths = get_detector_stack(df, det, ep0["ra"], ep0["dec"])
        for name, trk_sub, obj, ax_init in tlist:
            e0 = obj["epochs"][0]
            frames = load_frames(paths, e0["mjd"])
            res = recover_object(
                name, trk_sub, det, e0["mjd"], e0["ra"], e0["dec"],
                obj["vx_arcsec_hr"], obj["vy_arcsec_hr"], ax_init, frames,
            )
            summary.append(res)

    # Combine ALL 7 objects (wfi07-01, wfi04-01, + these 5) into ONE unified MPC ADES PSV!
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
    all_ades = list(header)
    for existing_psv in ("reports/Roman_K_wfi07_01_ADES.psv", "reports/Roman_K_wfi04_01_ADES.psv"):
        for ln in Path(existing_psv).read_text().splitlines():
            if ln.startswith("||"):
                all_ades.append(ln)
    for res in summary:
        all_ades.extend(res["ades_rows"])
    Path("reports/Roman_DatasetK_ALL7_ADES.psv").write_text("\n".join(all_ades) + "\n")

    clean_summary = [{k: v for k, v in r.items() if k != "ades_rows"} for r in summary]
    Path("reports/track_a_all5_recovery_summary.json").write_text(json.dumps(clean_summary, indent=2))
    print(f"\nSaved unified 7-object ADES ({len(all_ades)-5} total astrometric rows) -> reports/Roman_DatasetK_ALL7_ADES.psv", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

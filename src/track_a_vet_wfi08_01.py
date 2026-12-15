"""Single-Frame 12.8-Hour Multi-Filter (F146 + F106 + F158) Precision Recovery of Bright KBO GPU-wfi08-01.

Directly measures single-epoch astrometry, aperture-corrected total AB magnitudes, and
quadratic curvature `ax` for our brightest Kuiper Belt Object (F106 = 23.35 AB) across
individual Roman wfi08 exposures spanning ~12.8 hours.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import roman_datamodels as rdm
from astropy.time import Time

from track_a_vet_wfi07_01 import direct_download_roman_cal, measure_centroid


APCORR = {"F146": -0.2047, "F106": -0.1729, "F158": -0.2178}


def main() -> None:
    df = pd.read_parquet("data/roman_pid1083_obs.parquet")
    df["det"] = df["obs_id"].astype(str).str.extract(r"_(wfi\d\d)_")

    # Known 4-epoch sub-pixel solution for GPU-wfi08-01 at F106 H1 midpoint
    ref = json.loads(Path("reports/track_a_gpu17_subpixel_refined.json").read_text())["kbos"]
    w08 = next(c for c in ref if c["id"] == "GPU-wfi08-01")
    ep0 = w08["sub_epochs"][0]
    t0 = float(ep0["mjd"])
    ra0, dec0 = float(ep0["ra"]), float(ep0["dec"])
    vx0, vy0 = float(w08["vx_4ep_arcsec_hr"]), float(w08["vy_4ep_arcsec_hr"])
    cosd = float(np.cos(np.deg2rad(dec0)))

    # Select all F146 exposures + 4 evenly-spaced F106 + 4 evenly-spaced F158 on wfi08 near (ra0, dec0)
    sub = df[
        (df["det"] == "wfi08")
        & (np.hypot((df["s_ra"] - ra0) * cosd, df["s_dec"] - dec0) < 0.08)
    ].sort_values("t_min")
    f146 = sub[sub["filters"] == "F146"]
    f106 = sub[sub["filters"] == "F106"]
    f158 = sub[sub["filters"] == "F158"]
    picks = pd.concat([
        f146,
        f106.iloc[np.linspace(0, len(f106) - 1, min(4, len(f106))).astype(int)],
        f158.iloc[np.linspace(0, len(f158) - 1, min(4, len(f158))).astype(int)],
    ]).drop_duplicates("obs_id").sort_values("t_min")
    print(f"Selected {len(picks)} wfi08 exposures (F146={len(f146)}, F106=4, F158=4).", flush=True)

    dl_dir = Path("data/roman_multifilter/wfi08")
    dl_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for oid in picks["obs_id"].tolist():
        found = list(Path("data").rglob(f"{oid}_cal.asdf"))
        paths.append(found[0] if found else direct_download_roman_cal(oid, dl_dir))

    frames = []
    for p in paths:
        dm = rdm.open(p)
        data = np.asarray(dm.data, dtype=np.float64)
        dq = np.asarray(dm.dq, dtype=np.uint32)
        data[(dq & 0x03) != 0] = np.nan
        filt = str(dm.meta.instrument.optical_element)
        t_start = Time(dm.meta.exposure.start_time).utc
        t_end = Time(dm.meta.exposure.end_time).utc
        t_mid = Time(0.5 * (t_start.mjd + t_end.mjd), format="mjd", scale="utc")
        eph = dm.meta.ephemeris
        phot = dm.meta.photometry
        frames.append({
            "path": p, "filt": filt, "t_mid": t_mid, "dt_hr": (t_mid.mjd - t0) * 24.0,
            "data": data, "wcs": dm.meta.wcs,
            "ephemeris": {k: getattr(eph, k) for k in ("spatial_x", "spatial_y", "spatial_z")},
            "conv_mjysr": float(phot.conversion_megajanskys),
            "conv_mjysr_unc": float(phot.conversion_megajanskys_uncertainty),
            "pixel_area_sr": float(phot.pixel_area),
        })
    frames.sort(key=lambda r: r["dt_hr"])

    # Two-pass quadratic refinement
    p_ra = np.array([0.0012, vx0, 0.0])
    p_dec = np.array([0.0003, vy0, 0.0])
    rows = []
    for it, srch in enumerate([8, 4]):
        rows = []
        for fr in frames:
            dt = fr["dt_hr"]
            ra_p = ra0 + float(np.polyval(p_ra, dt)) / (3600.0 * cosd)
            dec_p = dec0 + float(np.polyval(p_dec, dt)) / 3600.0
            xp, yp = fr["wcs"].invert(ra_p, dec_p)
            if not (np.isfinite(xp) and np.isfinite(yp)):
                continue
            m = measure_centroid(
                fr["data"], fr["wcs"], float(xp), float(yp),
                fr["conv_mjysr"], fr["conv_mjysr_unc"], fr["pixel_area_sr"], srch=srch,
            )
            if m is not None:
                m["filt"] = fr["filt"]
                m["ab_mag_total"] = round(m["ab_mag"] + APCORR[fr["filt"]], 2) if np.isfinite(m["ab_mag"]) else np.nan
                m["mjd"] = float(fr["t_mid"].mjd)
                m["iso"] = fr["t_mid"].isot + "Z"
                m["dt_hr"] = dt
                m["obs_id"] = fr["path"].name
                m["ephemeris"] = fr["ephemeris"]
                m["_frame_data"] = fr["data"]
                rows.append(m)
        ts = np.array([r["dt_hr"] for r in rows])
        d_ra = (np.array([r["ra"] for r in rows]) - ra0) * cosd * 3600.0
        d_dec = (np.array([r["dec"] for r in rows]) - dec0) * 3600.0
        res0 = np.hypot(d_ra - np.polyval(p_ra, ts), d_dec - np.polyval(p_dec, ts))
        good = (res0 < (0.8 if it == 0 else 0.15)) & (np.array([r["peak_snr"] for r in rows]) > 5.0)
        if good.sum() >= 6:
            p_ra = np.polyfit(ts[good], d_ra[good], 2)
            p_dec = np.polyfit(ts[good], d_dec[good], 2)

    ts = np.array([r["dt_hr"] for r in rows])
    d_ra = (np.array([r["ra"] for r in rows]) - ra0) * cosd * 3600.0
    d_dec = (np.array([r["dec"] for r in rows]) - dec0) * 3600.0
    res_tot = np.hypot(d_ra - np.polyval(p_ra, ts), d_dec - np.polyval(p_dec, ts))
    clean_m = (res_tot < 0.15) & (np.array([r["peak_snr"] for r in rows]) > 5.0)

    print("\n=== Single-Frame Multi-Filter Recovery of Bright KBO GPU-wfi08-01 ===", flush=True)
    for r, rt, is_c in zip(rows, res_tot, clean_m):
        r["resid_tot_arcsec"] = round(float(rt), 4)
        r["is_clean"] = bool(is_c)
        mark = "OK " if is_c else "REJ"
        print(
            f"  [{mark}] {r['filt']:4} | {r['iso'][:22]} ({r['dt_hr']:+6.2f}h) | "
            f"RA={r['ra']:.6f} Dec={r['dec']:.6f} | resid={rt*1000:5.1f} mas | "
            f"Total AB={r['ab_mag_total']:5.2f} | SNR={r['peak_snr']:5.1f}",
            flush=True,
        )

    rms_clean = float(np.sqrt(np.mean(res_tot[clean_m]**2))) * 1000.0
    span_hr = float(ts[clean_m].max() - ts[clean_m].min())
    ax_meas = 2.0 * float(p_ra[0])
    ay_meas = 2.0 * float(p_dec[0])
    print(
        f"\n>>> GPU-wfi08-01 Single-Frame: {int(clean_m.sum())}/{len(rows)} clean over {span_hr:.2f} hr | "
        f"RMS={rms_clean:.1f} mas | vx={p_ra[1]:+.4f}\"/hr, ax={ax_meas:+.5f}\"/hr² | "
        f"vy={p_dec[1]:+.4f}\"/hr, ay={ay_meas:+.5f}\"/hr²",
        flush=True,
    )

    # Save postage-stamp grid
    n_show = len(rows)
    ncols = 5
    nrows = (n_show + ncols - 1) // ncols
    fig = plt.figure(figsize=(15, 2.7 * nrows))
    gs = fig.add_gridspec(nrows, ncols, hspace=0.35, wspace=0.12)
    for i, r in enumerate(rows):
        ax = fig.add_subplot(gs[i // ncols, i % ncols])
        ix, iy = int(round(r["x"])), int(round(r["y"]))
        cut = r["_frame_data"][iy - 15 : iy + 16, ix - 15 : ix + 16]
        vmin, vmax = np.nanpercentile(cut, [5, 99.5])
        ax.imshow(cut, origin="lower", cmap="gray_r", vmin=vmin, vmax=vmax)
        ax.plot(15, 15, "o", mec="lime" if r["is_clean"] else "red", mfc="none", ms=11, mew=1.5)
        ax.set_title(f"{r['filt']} {r['dt_hr']:+.2f}h\nAB={r['ab_mag_total']:.2f} ({r['resid_tot_arcsec']*1000:.0f}mas)", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        r.pop("_frame_data", None)
    fig.suptitle(
        f"GPU-wfi08-01 Single-Frame Multi-Filter Recovery ({int(clean_m.sum())}/{len(rows)} clean, {span_hr:.2f} hr, RMS={rms_clean:.1f} mas)\n"
        f"vx={p_ra[1]:+.4f}\"/hr (ax={ax_meas:+.5f}\"/hr²), vy={p_dec[1]:+.4f}\"/hr (ay={ay_meas:+.5f}\"/hr²)",
        fontsize=10.5,
    )
    out_png = Path("candidates/track_a_asteroids/Roman_K_wfi08_01_multifilter_dossier.png")
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    Path("reports/Roman_K_wfi08_01_dossier.json").write_text(json.dumps({
        "name": "GPU-wfi08-01",
        "n_clean": int(clean_m.sum()),
        "n_total": len(rows),
        "span_hr": round(span_hr, 2),
        "rms_clean_mas": round(rms_clean, 2),
        "vx_arcsec_hr": round(float(p_ra[1]), 4),
        "vy_arcsec_hr": round(float(p_dec[1]), 4),
        "ax_arcsec_hr2": round(ax_meas, 5),
        "ay_arcsec_hr2": round(ay_meas, 5),
        "epochs": rows,
    }, indent=2, default=str))
    print(f"Saved {out_png} and reports/Roman_K_wfi08_01_dossier.json", flush=True)


if __name__ == "__main__":
    main()

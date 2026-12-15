"""Empirical Roman WFI PSF Encircled-Energy Aperture Corrections (r = 2.5 px -> r = 10.0 px).

Measures the median flux ratio F(r <= 10 px) / F(r <= 2.5 px) across bright, isolated,
unsaturated field stars in F146, F106, and F158, and applies the resulting filter-specific
aperture corrections (in magnitudes) to all 7 Dataset K candidate tracklets to obtain
total AB magnitudes and calibrated (F106 - F158) near-IR colors.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import roman_datamodels as rdm
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder


def measure_filter_apcorr(asdf_paths: list[Path], r_ap: float = 2.5, r_tot: float = 10.0) -> dict:
    ratios = []
    for p in asdf_paths:
        dm = rdm.open(p)
        data = np.asarray(dm.data, dtype=np.float64)
        dq = np.asarray(dm.dq, dtype=np.uint32)
        bad = (dq & 0x03) != 0
        data[bad] = np.nan
        _, med, std = sigma_clipped_stats(data[np.isfinite(data)], sigma=3.0, maxiters=3)
        sub_img = np.where(np.isfinite(data), data - med, 0.0)
        finder = DAOStarFinder(fwhm=2.0, threshold=50.0 * std, exclude_border=True)
        tbl = finder(sub_img)
        if tbl is None or len(tbl) == 0:
            continue
        df = tbl.to_pandas().rename(columns={"x_centroid": "xcentroid", "y_centroid": "ycentroid"})
        # Select bright, clean, unsaturated point sources away from detector edges
        df = df[
            (df["sharpness"] > 0.35) & (df["sharpness"] < 0.95)
            & (df["roundness1"].abs() < 0.35) & (df["roundness2"].abs() < 0.35)
            & (df["peak"] > 80.0 * std) & (df["peak"] < 3000.0)
            & (df["xcentroid"] > 30) & (df["xcentroid"] < data.shape[1] - 30)
            & (df["ycentroid"] > 30) & (df["ycentroid"] < data.shape[0] - 30)
        ]
        # Require isolation: no other detected star within 22 px
        xs = df["xcentroid"].to_numpy()
        ys = df["ycentroid"].to_numpy()
        for i in range(len(xs)):
            d2 = (xs - xs[i]) ** 2 + (ys - ys[i]) ** 2
            d2[i] = 1e9
            if np.min(d2) < 22.0 ** 2:
                continue
            ix, iy = int(round(xs[i])), int(round(ys[i]))
            cut = data[iy - 16 : iy + 17, ix - 16 : ix + 17]
            if np.any(~np.isfinite(cut[6:27, 6:27])):
                continue
            yy, xx = np.mgrid[iy - 16 : iy + 17, ix - 16 : ix + 17]
            rr = np.hypot(xx - xs[i], yy - ys[i])
            bg_vals = cut[(rr >= 12.0) & (rr <= 16.0)]
            bg_loc = float(np.nanmedian(bg_vals))
            f_ap = float(np.nansum((cut - bg_loc)[rr <= r_ap]))
            f_tot = float(np.nansum((cut - bg_loc)[rr <= r_tot]))
            if f_ap > 0 and f_tot > f_ap:
                ratio = f_tot / f_ap
                if 1.0 < ratio < 2.0:
                    ratios.append(ratio)

    arr = np.array(ratios, dtype=np.float64)
    med_ratio = float(np.median(arr))
    mad_ratio = float(1.4826 * np.median(np.abs(arr - med_ratio)))
    apcorr_mag = float(-2.5 * np.log10(med_ratio))
    apcorr_err = float(1.0857 * mad_ratio / med_ratio)
    return {
        "n_stars": int(len(arr)),
        "ee_ratio_r10_over_r2p5": round(med_ratio, 4),
        "ee_ratio_mad": round(mad_ratio, 4),
        "apcorr_mag": round(apcorr_mag, 4),
        "apcorr_mag_err": round(apcorr_err, 4),
    }


def main() -> None:
    # Gather cached F146, F106, F158 frames across wfi07 and wfi12
    by_filt: dict[str, list[Path]] = {"F146": [], "F106": [], "F158": []}
    for p in sorted(Path("data").rglob("*_cal.asdf")):
        if len(by_filt["F146"]) >= 3 and len(by_filt["F106"]) >= 3 and len(by_filt["F158"]) >= 3:
            break
        try:
            dm = rdm.open(p)
            flt = str(dm.meta.instrument.optical_element)
            if flt in by_filt and len(by_filt[flt]) < 3:
                by_filt[flt].append(p)
        except Exception:
            continue

    apcorrs = {}
    print("=== Empirical Roman WFI PSF Aperture Corrections (r=2.5 px -> r=10.0 px) ===", flush=True)
    for flt, plist in by_filt.items():
        res = measure_filter_apcorr(plist)
        apcorrs[flt] = res
        print(
            f"  {flt}: n_stars={res['n_stars']:3d} | F(10px)/F(2.5px) = {res['ee_ratio_r10_over_r2p5']:.4f} "
            f"+/- {res['ee_ratio_mad']:.4f} | apcorr = {res['apcorr_mag']:+.4f} +/- {res['apcorr_mag_err']:.4f} mag",
            flush=True,
        )

    # Apply to all 7 tracklets
    all5 = json.loads(Path("reports/track_a_all5_recovery_summary.json").read_text())
    w07 = json.loads(Path("reports/Roman_K_wfi07_01_dossier.json").read_text())
    w04 = json.loads(Path("reports/Roman_K_wfi04_01_dossier.json").read_text())

    # Assemble aperture-corrected total AB mags and (F106 - F158) colors
    catalog_phot = []
    # wfi07-01
    w07_rows = [r for r in w07["epochs"] if r["resid_tot_arcsec"] < 0.15]
    w07_mags = {
        flt: round(float(np.median([r["ab_mag"] for r in w07_rows if r["filt"] == flt])), 2)
        for flt in ("F146", "F106", "F158")
    }
    w04_rows = [r for r in w04["epochs"] if r.get("is_clean", r.get("resid_tot_arcsec", 1.0) < 0.15)]
    w04_mags = {
        flt: round(float(np.median([r["ab_mag"] for r in w04_rows if r["filt"] == flt])), 2)
        for flt in ("F146", "F106", "F158")
    }

    entries = [
        ("Roman-K-wfi07-01", w07_mags),
        ("Roman-K-wfi04-01", w04_mags),
    ] + [(x["name"], {k: v[0] for k, v in x["filt_mags_ab"].items()}) for x in all5]

    print("\n=== Aperture-Corrected Total AB Magnitudes & (F106 - F158) Near-IR Colors ===", flush=True)
    for name, raw_mags in entries:
        tot = {flt: round(raw_mags[flt] + apcorrs[flt]["apcorr_mag"], 2) for flt in ("F146", "F106", "F158") if flt in raw_mags}
        y_minus_h = round(tot["F106"] - tot["F158"], 2) if ("F106" in tot and "F158" in tot) else None
        rec = {"name": name, "raw_r2p5_ab": raw_mags, "total_ab": tot, "color_F106_minus_F158": y_minus_h}
        catalog_phot.append(rec)
        print(
            f"  {name:18} | Total AB: F146={tot.get('F146')} F106={tot.get('F106')} F158={tot.get('F158')} | "
            f"(F106 - F158) = {y_minus_h:+.2f}" if y_minus_h is not None else f"  {name:18} | Total AB: {tot}",
            flush=True,
        )

    out = {"aperture_corrections_r2p5_to_r10": apcorrs, "tracklet_total_photometry": catalog_phot}
    Path("reports/track_a_aperture_corrections.json").write_text(json.dumps(out, indent=2))
    print("\nSaved reports/track_a_aperture_corrections.json", flush=True)


if __name__ == "__main__":
    main()

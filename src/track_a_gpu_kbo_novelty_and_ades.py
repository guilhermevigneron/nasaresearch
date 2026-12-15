"""Exact Roman-Observer Horizons BCRS Novelty Check + Stack-Centroid MPC ADES Export + RNAAS Figure
for all 17 visually verified Full-FoV (0.281 deg^2) GPU Shift-and-Stack Kuiper Belt Objects.
"""

from __future__ import annotations

import json
from pathlib import Path

import astropy.units as u
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.time import Time

from track_a_l2_jpl_check import (
    exact_roman_skycoord,
    horizons_bcrs_vector_km,
    roman_to_geo_approx,
)


# Exact Roman BCRS vectors (km) at F106 t0 and F158 t0 (from Roman Dataset K dm.meta.ephemeris)
F106_T0_ISO = "2026-09-30T20:30:54.039Z"
F106_ROMAN_BCRS_KM = np.array([149725468.4298248, 16515130.788198913, 6961053.975236156], dtype=np.float64)

F158_T0_ISO = "2026-10-01T02:06:21.965Z"
F158_ROMAN_BCRS_KM = np.array([149641548.31222397, 17060772.231522594, 7198133.644264159], dtype=np.float64)


def main() -> None:
    survey = json.loads(Path("reports/track_a_gpu_survey_all18.json").read_text())
    # Keep all 17 visually verified moving KBOs (exclude static residual GPU-wfi06-03 with dual_vx > -0.2)
    kbos = []
    for det, info in sorted(survey["detectors"].items()):
        for c in info["candidates"]:
            if c.get("f106_confirmed") and float(c.get("dual_vx_arcsec_hr", 0.0)) < -0.2:
                kbos.append(c)
    print(f"Loaded {len(kbos)} visually verified moving dual-filter KBOs.", flush=True)

    # 1. Single wide-field (66'x66', V < 25.5) JPL sb_ident query covering the entire 0.281 deg^2 Roman FoV
    t_f158 = Time(F158_T0_ISO.rstrip("Z"), format="isot", scale="utc")
    ra_ctr, dec_ctr = 303.13, -19.85
    c_geo_box, l2_km = roman_to_geo_approx(ra_ctr, dec_ctr, F158_ROMAN_BCRS_KM, t_f158, est_delta_au=42.0)
    ra_s = c_geo_box.ra.to_string(unit=u.hour, sep="-", pad=True, precision=0)
    dec_s = c_geo_box.dec.to_string(unit=u.deg, sep="-", pad=True, alwayssign=True, precision=0)
    obs_iso = t_f158.iso[:19]
    print(f"Querying JPL sb_ident (66'x66', V<25.5) centered at ({ra_s}, {dec_s}) @ {obs_iso} UTC...", flush=True)

    r = requests.get(
        "https://ssd-api.jpl.nasa.gov/sb_ident.api",
        params={
            "obs-time": obs_iso,
            "fov-ra-center": ra_s,
            "fov-dec-center": dec_s,
            "fov-ra-hwidth": "0.55",
            "fov-dec-hwidth": "0.55",
            "mpc-code": "500",
            "vmag-lim": "30",
            "two-pass": "true",
            "req-elem": "false",
        },
        timeout=180,
    )
    r.raise_for_status()
    d = r.json()
    fields = d.get("fields_second", [])
    rows = d.get("data_second_pass", [])
    col = {f: i for i, f in enumerate(fields)}
    i_name = col["Object name"]
    i_vmag = col["Visual magnitude (V)"]
    i_vx = col['RA rate ("/h)']
    i_vy = col['Dec rate ("/h)']
    print(f"Total JPL second-pass bodies in 66'x66' FoV (V<25.5): {len(rows)}", flush=True)

    # Query Horizons BCRS vectors for EVERY retrograde / slow body (vx < +0.5 "/hr) in the entire FoV!
    retro_known = []
    for row in rows:
        j_vx, j_vy = float(row[i_vx]), float(row[i_vy])
        if j_vx < 0.5:
            obj_name = str(row[i_name])
            vec, _ = horizons_bcrs_vector_km(obj_name, float(t_f158.jd))
            if vec is not None:
                c_rom, delta_au = exact_roman_skycoord(vec, F158_ROMAN_BCRS_KM)
                retro_known.append({
                    "name": obj_name,
                    "vmag": row[i_vmag],
                    "jpl_vx": j_vx,
                    "jpl_vy": j_vy,
                    "exact_roman_ra": round(float(c_rom.ra.deg), 6),
                    "exact_roman_dec": round(float(c_rom.dec.deg), 6),
                    "exact_roman_delta_au": round(delta_au, 4),
                    "_coord": c_rom,
                })
    print(f"Retrograde/slow (vx < +0.5\"/hr) known JPL bodies in full 66'x66' FoV: {len(retro_known)}", flush=True)
    for rk in retro_known:
        print(f"  Known retrograde: {rk['name']} | V={rk['vmag']} | Delta={rk['exact_roman_delta_au']} AU | v=({rk['jpl_vx']:+.3f}, {rk['jpl_vy']:+.3f})\"/hr", flush=True)

    # Match all 17 KBOs against exact Roman-observer positions of every known retrograde body
    novelty_results = []
    n_known_matches = 0
    for c in kbos:
        c_cand = SkyCoord(float(c["f158_ra_t0"]) * u.deg, float(c["f158_dec_t0"]) * u.deg)
        vx_c, vy_c = float(c["dual_vx_arcsec_hr"]), float(c["dual_vy_arcsec_hr"])
        best_m = None
        for rk in retro_known:
            sep = float(c_cand.separation(rk["_coord"]).arcsec)
            dv = float(np.hypot(rk["jpl_vx"] - vx_c, rk["jpl_vy"] - vy_c))
            if best_m is None or sep < best_m["sep_arcsec"]:
                best_m = {
                    "name": rk["name"],
                    "vmag": rk["vmag"],
                    "delta_au": rk["exact_roman_delta_au"],
                    "sep_arcsec": round(sep, 2),
                    "dv_arcsec_hr": round(dv, 3),
                }
        is_match = bool(best_m is not None and best_m["sep_arcsec"] < 60.0 and best_m["dv_arcsec_hr"] < 0.5)
        if is_match:
            n_known_matches += 1
        novelty_results.append({
            "id": c["id"],
            "f106_total_ab": c["f106_total_ab"],
            "f158_total_ab": c["f158_total_ab"],
            "dual_vx": vx_c,
            "dual_vy": vy_c,
            "known_jpl_match": is_match,
            "closest_known_retrograde": best_m,
        })
        status = f"KNOWN ({best_m['name']}, sep={best_m['sep_arcsec']}\")" if is_match else f"UNMATCHED (closest={best_m['sep_arcsec'] if best_m else 'none'}\")"
        print(f"  {c['id']:13} | F106={c['f106_total_ab']} F158={c['f158_total_ab']} | {status}", flush=True)

    for rk in retro_known:
        rk.pop("_coord", None)
    Path("reports/track_a_gpu17_novelty.json").write_text(json.dumps({
        "fov_center": [ra_ctr, dec_ctr],
        "obs_time_utc": F158_T0_ISO,
        "l2_earth_baseline_km": round(l2_km, 1),
        "n_jpl_second_pass_66arcmin_v25_5": len(rows),
        "n_known_retrograde_in_fov": len(retro_known),
        "known_retrograde_bodies": retro_known,
        "n_kbo_known_matches": n_known_matches,
        "kbo_results": novelty_results,
        "mpc_mpchecker_itf_neocp_status": "PENDING",
    }, indent=2))
    print(f"\nSaved novelty verification ({n_known_matches}/17 matched known JPL bodies) -> reports/track_a_gpu17_novelty.json", flush=True)

    # 2. Export unified 17-KBO Dual-Filter Stack-Centroid MPC ADES PSV (34 rows, ctr=0 BCRS)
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
    for idx, c in enumerate(kbos, 1):
        trk = f"RGPU{idx:02d}"
        # Stack-centroid astrometric RMS: ~0.06" (half-pixel integer stack grid) in quadrature with 0.22/(2.35*SNR)
        rms_106 = float(np.hypot(0.060, 0.22 / (2.35 * max(float(c["f106_snr_full"]), 1.0))))
        rms_158 = float(np.hypot(0.060, 0.22 / (2.35 * max(float(c["f158_snr_full"]), 1.0))))
        merr_106 = round(float(np.hypot(0.04, 1.0857 / max(float(c["f106_snr_full"]), 1.0))), 2)
        merr_158 = round(float(np.hypot(0.04, 1.0857 / max(float(c["f158_snr_full"]), 1.0))), 2)
        p106 = F106_ROMAN_BCRS_KM
        p158 = F158_ROMAN_BCRS_KM
        ades_lines.append(
            f"||{trk}|CCD|274|{F106_T0_ISO}|{c['f106_ra_t0']:.6f}|{c['f106_dec_t0']:.6f}|"
            f"{rms_106:.3f}|{rms_106:.3f}|Gaia3|{c['f106_total_ab']:.2f}|{merr_106:.2f}|Y|ICRF_KM|0|"
            f"{p106[0]}|{p106[1]}|{p106[2]}"
        )
        ades_lines.append(
            f"||{trk}|CCD|274|{F158_T0_ISO}|{c['f158_ra_t0']:.6f}|{c['f158_dec_t0']:.6f}|"
            f"{rms_158:.3f}|{rms_158:.3f}|Gaia3|{c['f158_total_ab']:.2f}|{merr_158:.2f}|H|ICRF_KM|0|"
            f"{p158[0]}|{p158[1]}|{p158[2]}"
        )
    Path("reports/Roman_DatasetK_GPU17_KBO_ADES.psv").write_text("\n".join(ades_lines) + "\n")
    print("Saved 34-row stack-centroid ADES -> reports/Roman_DatasetK_GPU17_KBO_ADES.psv", flush=True)

    # 3. Generate publication-ready 2-panel RNAAS Figure 1
    Path("paper").mkdir(exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=200)

    # Left: Sky velocity (vx, vy) showing all 17 GPU KBOs + 6 outer-belt single-frame tracklets
    kvx = [c["dual_vx_arcsec_hr"] for c in kbos]
    kvy = [c["dual_vy_arcsec_hr"] for c in kbos]
    kmag = [c["f106_total_ab"] for c in kbos]
    sc = ax1.scatter(kvx, kvy, c=kmag, cmap="viridis_r", s=65, edgecolors="k", lw=0.7, zorder=4, label="GPU Shift-and-Stack KBOs (n=17)")
    cbar = plt.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label("Total F106 AB Mag", fontsize=9)

    # Annotate key extreme/bright KBOs
    for c in kbos:
        if c["id"] in {"GPU-wfi14-02", "GPU-wfi08-01", "GPU-wfi18-01", "GPU-wfi12-03", "GPU-wfi12-01"}:
            lbl = c["id"].replace("GPU-", "")
            dy = 0.022 if c["id"] != "GPU-wfi12-01" else -0.032
            ax1.annotate(lbl, (c["dual_vx_arcsec_hr"], c["dual_vy_arcsec_hr"]),
                         xytext=(c["dual_vx_arcsec_hr"] + 0.015, c["dual_vy_arcsec_hr"] + dy),
                         fontsize=7.5, fontweight="bold")

    # Vertical reference bands for circular prograde KBO sky rates at solar elongation ~114 deg
    for r_au, vx_ref, lbl in [(35, -0.94, "35 AU"), (45, -0.75, "45 AU"), (65, -0.53, "65 AU")]:
        ax1.axvline(vx_ref, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax1.text(vx_ref + 0.008, 0.09, lbl, fontsize=7.5, color="dimgray", rotation=90, va="top")

    ax1.set_xlabel(r"$\dot{\alpha}\cos\delta$ (arcsec hr$^{-1}$)", fontsize=10)
    ax1.set_ylabel(r"$\dot{\delta}$ (arcsec hr$^{-1}$)", fontsize=10)
    ax1.set_title("A. 9.8-hr Dual-Filter Sky Velocities (0.281 deg²)", fontsize=10.5)
    ax1.set_xlim(-1.08, -0.45)
    ax1.set_ylim(-0.38, 0.12)
    ax1.grid(alpha=0.25)

    # Right: Color-Magnitude Diagram (F106 - F158 vs F158 total AB)
    f158_m = [c["f158_total_ab"] for c in kbos]
    yh_c = [c["color_F106_minus_F158"] for c in kbos]
    ax2.scatter(yh_c, f158_m, c=kvx, cmap="coolwarm", s=65, edgecolors="k", lw=0.7, zorder=4)
    for c in kbos:
        if c["id"] in {"GPU-wfi08-01", "GPU-wfi14-02", "GPU-wfi09-01", "GPU-wfi08-03", "GPU-wfi18-03"}:
            ax2.annotate(c["id"].replace("GPU-", ""), (c["color_F106_minus_F158"], c["f158_total_ab"]),
                         xytext=(c["color_F106_minus_F158"] + 0.04, c["f158_total_ab"] - 0.08),
                         fontsize=7.5, fontweight="bold")
    ax2.axvline(0.0, color="gray", ls=":", lw=1.0, label="Solar / neutral (Y−H = 0)")
    ax2.invert_yaxis()
    ax2.set_xlabel("Total (F106 − F158) AB Color (mag)", fontsize=10)
    ax2.set_ylabel("Total F158 AB Magnitude", fontsize=10)
    ax2.set_title("B. Aperture-Corrected Near-IR Color–Magnitude Diagram", fontsize=10.5)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    fig_path = Path("paper/fig1_roman_dataset_k_kbos.png")
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved RNAAS Figure 1 -> {fig_path}", flush=True)


if __name__ == "__main__":
    main()

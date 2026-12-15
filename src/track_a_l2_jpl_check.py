"""Track A Exact Roman-Observer L2 Novelty Check (All 7 Dataset K Tracklets).

Upgrades the L2 parallax check to resolve all review findings:
1. Uses each candidate's own exact epoch-0 Roman BCRS state vector (from its ADES file).
2. Reads JPL sb_ident.api `fields_second` by column name (no hard-coded column indices).
3. For every velocity-matched known body (|dvx| < 3.0, |dvy| < 3.0 "/hr), queries JPL Horizons
   (EPHEM_TYPE=VECTORS, CENTER=500@0 BCRS, KM-S) at the candidate's exact UTC JD to obtain that
   known object's own exact 3D BCRS vector (X, Y, Z), subtracts Roman's exact BCRS vector, and
   computes the exact Roman-centered astrometric separation (exact per-object 1/Delta parallax).
4. Applies an explicit automated match threshold (sep_roman_arcsec < 60" AND dv < 2.5 "/hr)
   and explicitly marks MPC MPChecker / ITF / NEOCP cross-checks as PENDING.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import astropy.units as u
import numpy as np
import requests
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.time import Time


AU_KM = 149_597_870.7
MATCH_SEP_ARCSEC = 60.0
MATCH_DV_ARCSEC_HR = 2.5


def parse_ades_first_row(psv_path: Path) -> dict:
    """Read the first observation row (with exact UTC ISO, RA, Dec, and Roman BCRS X/Y/Z km)."""
    for ln in psv_path.read_text().splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("!") or ln.startswith("permID"):
            continue
        parts = ln.split("|")
        # permID|provID|trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat|mag|rmsMag|band|sys|ctr|pos1|pos2|pos3
        return {
            "trkSub": parts[2].strip(),
            "obsTime": parts[5].strip(),
            "ra": float(parts[6]),
            "dec": float(parts[7]),
            "roman_bcrs_km": np.array([float(parts[16]), float(parts[17]), float(parts[18])], dtype=np.float64),
        }
    raise RuntimeError(f"No data rows in {psv_path}")


def roman_to_geo_approx(ra_deg: float, dec_deg: float, roman_bcrs_km: np.ndarray, t_utc: Time, est_delta_au: float) -> tuple[SkyCoord, float]:
    """Approximate geocentric center for the wide 42'x42' sb_ident search box."""
    earth_bcrs_km = get_body_barycentric("earth", t_utc).xyz.to(u.km).value
    r_l2_km = roman_bcrs_km - earth_bcrs_km
    l2_dist_km = float(np.linalg.norm(r_l2_km))
    ra_r, dec_r = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    u_hat = np.array([np.cos(dec_r) * np.cos(ra_r), np.cos(dec_r) * np.sin(ra_r), np.sin(dec_r)])
    vec_geo = est_delta_au * AU_KM * u_hat + r_l2_km
    vec_geo /= np.linalg.norm(vec_geo)
    ra_g = float(np.rad2deg(np.arctan2(vec_geo[1], vec_geo[0])) % 360.0)
    dec_g = float(np.rad2deg(np.arcsin(np.clip(vec_geo[2], -1.0, 1.0))))
    return SkyCoord(ra_g * u.deg, dec_g * u.deg), l2_dist_km


def horizons_bcrs_vector_km(obj_name: str, jd_utc: float) -> tuple[np.ndarray | None, float | None]:
    """Query JPL Horizons for a known small body's exact BCRS (500@0) position vector in km."""
    # Extract clean designation for Horizons COMMAND (e.g., "125356 (2001 VW62)" -> "125356;" or "(2008 AA16)" -> "DES=2008 AA16;")
    m_num = re.match(r"^\s*(\d+)\b", obj_name)
    m_des = re.search(r"\(([^)]+)\)", obj_name)
    if m_num:
        cmd = f"'{m_num.group(1)};'"
    elif m_des:
        cmd = f"'DES={m_des.group(1)};'"
    else:
        cmd = f"'DES={obj_name.strip()};'"
    try:
        r = requests.get(
            "https://ssd.jpl.nasa.gov/api/horizons.api",
            params={
                "format": "json",
                "COMMAND": cmd,
                "OBJ_DATA": "NO",
                "MAKE_EPHEM": "YES",
                "EPHEM_TYPE": "VECTORS",
                "CENTER": "500@0",
                "REF_PLANE": "FRAME",
                "VEC_CORR": "'LT+S'",
                "TLIST": f"{jd_utc:.6f}",
                "OUT_UNITS": "KM-S",
                "CSV_FORMAT": "YES",
            },
            timeout=30,
        )
        r.raise_for_status()
        txt = r.json().get("result", "")
        in_soe = False
        for ln in txt.splitlines():
            if ln.startswith("$$SOE"):
                in_soe = True
                continue
            if ln.startswith("$$EOE"):
                break
            if in_soe and "," in ln:
                parts = [p.strip() for p in ln.split(",")]
                # JDTDB, Calendar Date, X, Y, Z, VX, VY, VZ, LT, RG, RR
                vec = np.array([float(parts[2]), float(parts[3]), float(parts[4])], dtype=np.float64)
                rg_au = float(np.linalg.norm(vec)) / AU_KM
                return vec, rg_au
    except Exception:
        pass
    return None, None


def exact_roman_skycoord(obj_bcrs_km: np.ndarray, roman_bcrs_km: np.ndarray) -> tuple[SkyCoord, float]:
    """Compute exact Roman-observer astrometric SkyCoord and range (AU) from BCRS vectors."""
    rel = obj_bcrs_km - roman_bcrs_km
    dist_au = float(np.linalg.norm(rel)) / AU_KM
    u_vec = rel / np.linalg.norm(rel)
    ra_deg = float(np.rad2deg(np.arctan2(u_vec[1], u_vec[0])) % 360.0)
    dec_deg = float(np.rad2deg(np.arcsin(np.clip(u_vec[2], -1.0, 1.0))))
    return SkyCoord(ra_deg * u.deg, dec_deg * u.deg), dist_au


def check_target_exact_roman(name: str, psv_path: Path, vx: float, vy: float, est_delta_au: float) -> dict:
    obs = parse_ades_first_row(psv_path)
    t_utc = Time(obs["obsTime"].rstrip("Z"), format="isot", scale="utc")
    ra, dec = obs["ra"], obs["dec"]
    roman_bcrs_km = obs["roman_bcrs_km"]

    c_geo_box, l2_dist_km = roman_to_geo_approx(ra, dec, roman_bcrs_km, t_utc, est_delta_au)
    ra_s = c_geo_box.ra.to_string(unit=u.hour, sep="-", pad=True, precision=0)
    dec_s = c_geo_box.dec.to_string(unit=u.deg, sep="-", pad=True, alwayssign=True, precision=0)
    obs_iso = t_utc.iso[:19]

    print(f"\n=== Exact Roman-Observer L2 Check: {name} ({obs['trkSub']}) ===", flush=True)
    print(f"  Epoch UTC: {obs_iso} (JD={t_utc.jd:.6f}) | Roman-Earth L2={l2_dist_km:,.0f} km", flush=True)

    # Wide 42'x42' geocentric search box (0.35 deg half-width) captures all L2 parallaxes from Delta >= 1.5 AU
    r = requests.get(
        "https://ssd-api.jpl.nasa.gov/sb_ident.api",
        params={
            "obs-time": obs_iso,
            "fov-ra-center": ra_s,
            "fov-dec-center": dec_s,
            "fov-ra-hwidth": "0.35",
            "fov-dec-hwidth": "0.35",
            "mpc-code": "500",
            "vmag-lim": "30",
            "two-pass": "true",
            "req-elem": "false",
        },
        timeout=120,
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

    print(f"  JPL sb_ident second-pass objects in 42'x42' box (V<30): {len(rows)}", flush=True)

    c_cand = SkyCoord(ra * u.deg, dec * u.deg)
    vel_checked = []
    automated_matches = []
    for row in rows:
        j_vx, j_vy = float(row[i_vx]), float(row[i_vy])
        if abs(j_vx - vx) < 3.0 and abs(j_vy - vy) < 3.0:
            dv = float(np.hypot(j_vx - vx, j_vy - vy))
            obj_name = str(row[i_name])
            obj_vec, r_helio_au = horizons_bcrs_vector_km(obj_name, float(t_utc.jd))
            if obj_vec is not None:
                c_rom, delta_rom_au = exact_roman_skycoord(obj_vec, roman_bcrs_km)
                sep_rom = float(c_cand.separation(c_rom).arcsec)
            else:
                delta_rom_au, sep_rom = None, None
            rec = {
                "name": obj_name,
                "vmag": row[i_vmag],
                "jpl_vx": j_vx,
                "jpl_vy": j_vy,
                "dv_arcsec_hr": round(dv, 3),
                "exact_roman_delta_au": round(delta_rom_au, 4) if delta_rom_au is not None else None,
                "exact_roman_sep_arcsec": round(sep_rom, 2) if sep_rom is not None else None,
            }
            vel_checked.append(rec)
            if sep_rom is not None and sep_rom < MATCH_SEP_ARCSEC and dv < MATCH_DV_ARCSEC_HR:
                automated_matches.append(rec)

    vel_checked.sort(key=lambda x: x["exact_roman_sep_arcsec"] if x["exact_roman_sep_arcsec"] is not None else 1e9)
    print(f"  Velocity-matched bodies evaluated via Horizons BCRS vectors: {len(vel_checked)}", flush=True)
    print(f"  Automated matches (sep < {MATCH_SEP_ARCSEC}\" AND dv < {MATCH_DV_ARCSEC_HR}\"/hr): {len(automated_matches)}", flush=True)
    for m in vel_checked[:5]:
        print(f"    -> {m}", flush=True)

    return {
        "name": name,
        "trkSub": obs["trkSub"],
        "obs_time_utc": obs["obsTime"],
        "roman_ra_deg": ra,
        "roman_dec_deg": dec,
        "vx_arcsec_hr": vx,
        "vy_arcsec_hr": vy,
        "l2_earth_baseline_km": round(l2_dist_km, 1),
        "vmag_lim": 30.0,
        "horizons_vec_corr": "LT+S",
        "n_jpl_second_pass_42arcmin_v30": len(rows),
        "n_velocity_checked_horizons": len(vel_checked),
        "n_automated_matches": len(automated_matches),
        "match_thresholds": {"sep_arcsec": MATCH_SEP_ARCSEC, "dv_arcsec_hr": MATCH_DV_ARCSEC_HR},
        "closest_exact_roman_matches": vel_checked[:5],
        "mpc_mpchecker_itf_neocp_status": "PENDING",
    }


def main() -> None:
    targets = [
        ("Roman-K-wfi12-01", Path("reports/Roman_K_wfi12_01_ADES.psv"), -0.9018, -0.3057, 35.0),
        ("Roman-K-wfi07-01", Path("reports/Roman_K_wfi07_01_ADES.psv"), +1.754, -1.382, 4.3),
        ("Roman-K-wfi02-01", Path("reports/Roman_K_wfi02_01_ADES.psv"), +1.4909, +0.2610, 4.8),
        ("Roman-K-wfi02-02", Path("reports/Roman_K_wfi02_02_ADES.psv"), +2.4448, -1.1445, 4.2),
        ("Roman-K-wfi04-01", Path("reports/Roman_K_wfi04_01_ADES.psv"), +3.816, -0.060, 3.6),
        ("Roman-K-wfi02-03", Path("reports/Roman_K_wfi02_03_ADES.psv"), +1.9418, +0.8278, 4.3),
        ("Roman-K-wfi11-01", Path("reports/Roman_K_wfi11_01_ADES.psv"), +4.6203, +0.3267, 3.4),
    ]
    results = [check_target_exact_roman(n, p, vx, vy, d) for n, p, vx, vy, d in targets]
    out = Path("reports/track_a_l2_jpl_verification.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved exact Roman-observer L2 verification -> {out}", flush=True)


if __name__ == "__main__":
    main()

"""Unit tests for critical Roman Space Telescope astrometric, parallax, and MPC ADES invariants."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from track_a_l2_jpl_check import AU_KM, exact_roman_skycoord


def test_exact_roman_parallax_scales_inversely_with_distance() -> None:
    """A 1.5e6 km transverse L2 offset shifts apparent position by ~(1.5e6 / (Delta * AU_KM)) rad."""
    roman_bcrs = np.array([0.0, 1.5e6, 0.0])  # +1.5M km along +Y
    obj_near = np.array([2.0 * AU_KM, 0.0, 0.0])   # 2 AU along +X
    obj_far = np.array([40.0 * AU_KM, 0.0, 0.0])   # 40 AU along +X
    c_near, d_near = exact_roman_skycoord(obj_near, roman_bcrs)
    c_far, d_far = exact_roman_skycoord(obj_far, roman_bcrs)
    assert np.isclose(d_near, 2.0, atol=1e-3)
    assert np.isclose(d_far, 40.0, atol=1e-3)
    # Parallax angle at 2 AU must be ~20x larger than at 40 AU (geometry-independent SkyCoord.separation)
    c_origin = SkyCoord(0.0 * u.deg, 0.0 * u.deg)
    ang_near = float(c_origin.separation(c_near).arcsec)
    ang_far = float(c_origin.separation(c_far).arcsec)
    assert np.isclose(ang_near / ang_far, 20.0, rtol=1e-3)


def test_ades_psv_structure() -> None:
    """Validate both unified ADES PSV files exist, have required headers, 19 columns, and valid bands."""
    for fname, min_rows in [("Roman_DatasetK_ALL7_ADES.psv", 80), ("Roman_DatasetK_GPU17_KBO_ADES.psv", 64)]:
        psv = ROOT / "reports" / fname
        assert psv.exists(), f"Missing required ADES file: {psv}"
        lines = [ln for ln in psv.read_text().splitlines() if ln.strip()]
        assert lines[0] == "# version=2017"
        for req_hdr in ("# observatory", "# submitter", "# observers", "# measurers", "# telescope"):
            assert any(ln.startswith(req_hdr) for ln in lines), f"Missing {req_hdr} in {fname}"
        data_lines = [ln for ln in lines if not ln.startswith("#") and not ln.startswith("!") and not ln.startswith("permID")]
        assert len(data_lines) >= min_rows
        for ln in data_lines:
            cols = ln.split("|")
            assert len(cols) == 19, f"Expected 19 ADES columns, got {len(cols)}: {ln}"
            assert cols[13] in {"w", "Y", "H"}, f"Unexpected Roman ADES band: {cols[13]}"
            assert cols[15] in {"0", "399"}, f"Unexpected ADES ctr: {cols[15]}"


def test_gpu17_ades_has_four_epochs_per_unique_kbo_and_no_romk03_duplicate() -> None:
    """Ensure Roman_DatasetK_GPU17_KBO_ADES.psv has 4 epochs per KBO and omits duplicate RGPU11 (=ROMK03)."""
    psv = ROOT / "reports" / "Roman_DatasetK_GPU17_KBO_ADES.psv"
    data_lines = [ln.split("|") for ln in psv.read_text().splitlines() if ln.startswith("||")]
    counts = Counter(cols[2].strip() for cols in data_lines)
    assert "RGPU11" not in counts, "RGPU11 duplicates ROMK03 and must not appear in GPU17 ADES"
    assert len(counts) == 16
    assert all(n == 4 for n in counts.values()), f"Expected 4 epochs per KBO, got {dict(counts)}"

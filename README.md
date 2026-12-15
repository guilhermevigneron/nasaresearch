# Roman Space Telescope Commissioning Dataset K — Moving Solar System Object & Kuiper Belt Census

Open-source pipeline, calibrated astrometry, visual verification cards, and draft *Research Note of the AAS* (RNAAS) manuscript analyzing the full 18-detector (`0.281 deg²`) Nancy Grace Roman Space Telescope Wide Field Instrument (WFI) field of view in **Commissioning Dataset K** (MAST PID `1083`, `2026 September 30 – October 1` UTC).

## Headline Results
- **23 unique, visually verified moving Solar System candidate tracklets** across `F146`, `F106`, and `F158`:
  - **7 single-frame multi-filter tracklets** (`8.26–12.82 hr`, `13.7–28.4 mas` 2D RMS, `88` calibrated `ctr = 0` BCRS ADES rows): `6` prograde outer-belt/Hilda/Jupiter Trojan candidates (`23.3–25.5 AB`) and `1` retrograde KBO (`Roman-K-wfi12-01`, `12/12` epochs, `19.1 mas` RMS, `ax = +0.00286 "/hr²`).
  - **17 dual-filter GPU Shift-and-Stack Kuiper Belt / TNO candidate tracklets** (`23.35–27.15 AB` in sub-pixel `NaN`-safe stacks, `5.4–24.0 mas` 4-epoch RMS over `7.74–7.92 hr`, including blind recovery of `Roman-K-wfi12-01`, `12.39 hr` `9.1 mas` single-frame recovery of `GPU-wfi08-01`, and distant TNO candidate `GPU-wfi14-02` at `vx = -0.5648 "/hr`).
- **End-to-end dual-filter (`F158 + F106`) empirical-PSF sensitivity (`wfi12`, `626`/`584`-star PSFs, `175` injections across `25.0–28.0 AB`, Wilson 68% CIs):** `96%` (`25.0`), `92%` (`25.5`), `88%` (`26.0`), `80%` (`26.5`), `60%` (`27.0`), `4%` (`27.5`), `0%` (`28.0 AB`), giving **`m_50 = 27.09 AB`** (`27.19 AB` in `F158` discovery alone); `0 / 5` time-scrambled null realizations produced a peak (`< 0.60` non-stationary false alarms/detector at `95%` CL).
- **Exact Roman-observer JPL `sb_ident` (`V < 30`) + Horizons BCRS (`LT+S`) check:** `0` automated matches (`< 60″`); `2020 KO54` (`RA_3sigma = 21.2°`) sits `280.2″` from `GPU-wfi05-04`. All detections are single-night candidate tracklets pending MPC `MPChecker`/`ITF`/`NEOCP` linkage.

## Key Artifacts
- **Consolidated Report:** [DISCOVERY_REPORT.md](DISCOVERY_REPORT.md)
- **Draft RNAAS Manuscript & Figure:** [paper/rnaas_roman_dataset_k.md](paper/rnaas_roman_dataset_k.md), [paper/rnaas_roman_dataset_k.tex](paper/rnaas_roman_dataset_k.tex), [paper/fig1_roman_dataset_k_kbos.png](paper/fig1_roman_dataset_k_kbos.png)
- **Draft MPC ADES Files (`ctr = 0`, BCRS):** [reports/Roman_DatasetK_ALL7_ADES.psv](reports/Roman_DatasetK_ALL7_ADES.psv) (`88` rows), [reports/Roman_DatasetK_GPU17_KBO_ADES.psv](reports/Roman_DatasetK_GPU17_KBO_ADES.psv) (`64` rows, `16` unique new KBOs × `4` sub-stacks)
- **Visual Verification Cards:** `candidates/track_a_asteroids/` (single-frame multi-filter grids) and `candidates/track_a_gpu_survey/` (all 17 dual-filter KBO cards)

## Setup & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

## How to Reproduce (End-to-End Pipeline Order)

Large MAST Roman Level-2 `_cal.asdf` inputs (`data/`) are gitignored and streamed on demand by each script. Run from the repository root:

```bash
# 1. Empirical Roman WFI PSF aperture corrections (F106, F146, F158)
python src/track_a_aperture_correction.py

# 2. Single-frame multi-filter tracklet sweeps & precision recovery (88 ADES rows)
python src/track_a_sweep_detectors.py
python src/track_a_sweep_remaining10.py
python src/track_a_vet_wfi07_01.py
python src/track_a_vet_wfi04_01.py
python src/track_a_recover_all5.py
python src/track_a_l2_jpl_check.py          # V < 30 + Horizons LT+S novelty check

# 3. Full 18-detector (0.281 deg^2) RTX GPU Shift-and-Stack KBO survey + sub-pixel 4-epoch ADES
python src/track_a_gpu_survey_all18.py      # 24x F158 discovery + 24x F106 confirmation
python src/track_a_gpu17_subpixel_phot_ades.py   # Sub-pixel NaN-safe phot & 64-row ADES
python src/track_a_vet_wfi08_01.py          # 12.39-hr single-frame curvature of GPU-wfi08-01
python src/track_a_gpu_kbo_novelty_and_ades.py   # V < 30 + Horizons LT+S novelty & Figure 1

# 4. End-to-end dual-filter empirical-PSF completeness benchmark (wfi12)
python src/track_a_gpu_injection_recovery.py
```

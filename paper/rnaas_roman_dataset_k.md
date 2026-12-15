# Deep Dual-Filter Moving-Object Census of the Nancy Grace Roman Space Telescope Commissioning Dataset K: Seven Single-Frame Outer-Belt Tracklets and Seventeen Shift-and-Stack Kuiper Belt Objects to 27.2 AB

**Author:** Guilherme Vigneron  
**Target Journal:** *Research Notes of the AAS* (RNAAS)  
**Date:** December 15, 2026  

---

## Abstract

We present a moving-object census of the 18-detector (`0.281 deg²`) Roman Space Telescope Wide Field Instrument field in Commissioning Dataset K (MAST PID `1083`, `2026 September 30 – October 1` UTC, elongation `113.88°`). Single-frame linking across `F146`, `F106`, and `F158` (`8.3–12.8 hr`) recovers 7 candidate tracklets (`13.7–28.4 mas` RMS): 6 prograde outer-belt/Trojan candidates (`23.3–25.5 AB`) and 1 retrograde Kuiper Belt Object (`Roman-K-wfi12-01`, `ax = +0.00286 "/hr²`). A GPU shift-and-stack search (`24 × F158` + `24 × F106`, `5.59 hr` gap) yields 17 visually verified KBO candidates (`23.35–27.15 AB`, `5.4–24.0 mas` 4-epoch RMS; end-to-end `m_50 = 27.09 AB` on `wfi12`). Single-frame recovery of `GPU-wfi08-01` (`11/11` epochs, `9.1 mas` RMS) measures `ax = +0.00187 "/hr²` (`r ≈ 44 AU`). All detections are single-night candidate tracklets pending MPC linkage.

---

## 1. Observations and Calibration

Commissioning Dataset K (MAST PID `1083`, publicly released 2026 December 7) provides repeated dithered WFI imaging (`0.11″ px⁻¹`, 18 `4088 × 4088` HgCdTe detectors spanning `0.281 deg²`) near `(α, δ) ≈ (303.1°, -19.8°)` across `F146` (`0.93–2.0 μm`), `F106` (`Y`), and `F158` (`H`). Each Level-2 `_cal.asdf` exposure is masked for `DO_NOT_USE | SATURATED` (`dq & 0x03 != 0`), retaining `JUMP_DET` (`0x04`) which flags moving point sources. Exposure midpoints are computed in UTC from `0.5 × (start_time + end_time)`.

Flux densities in `DN s⁻¹` are converted to Janskys via `dm.meta.photometry.conversion_megajanskys × pixel_area`. Empirical PSF encircled-energy aperture corrections (`r = 2.5 px → 10.0 px`) measured from `740` bright, isolated field stars yield `-0.173 ± 0.033 mag` (`F106`, `n = 138`), `-0.205 ± 0.037 mag` (`F146`, `n = 404`), and `-0.218 ± 0.039 mag` (`F158`, `n = 198`).

---

## 2. Single-Frame Multi-Filter Tracklets

Linking `F146` detections across the 11 detectors linked in the initial single-frame `F146` sweep (with `wfi13`/`wfi14` having `3` primary-pointing `F146` frames and `wfi08/09/10/16/18` covered in the full 18-detector GPU shift-and-stack below) and recovering each candidate in `F106` and `F158` yields **7 visually verified single-night tracklets** (`88` observations, `13.7–28.4 mas` RMS, `8.26–12.82 hr` arcs): 6 prograde outer-belt/Hilda/Jupiter Trojan candidates (`Roman-K-wfi07-01`, `wfi02-01`, `wfi02-02`, `wfi04-01`, `wfi02-03`, `wfi11-01`; `r ≈ 3.6–5.2 AU`, `23.29–25.46 AB`) and 1 retrograde KBO (`Roman-K-wfi12-01`, `12/12` epochs, `19.1 mas` RMS, `ax = +0.00286 "/hr²`, `F146 = 24.65`, `F106 = 25.00`, `F158 = 25.06 AB`).

---

## 3. Full-FoV GPU Shift-and-Stack Kuiper Belt Survey & Sub-Pixel Refinement

All 18 WFI detectors contain `48` `F158` and `44–48` `F106` exposures on the primary pointing. For initial blind discovery on an NVIDIA RTX 5060 Ti GPU, we align `24` evenly-spaced `F158` frames (`4.04 hr`) to frame 0, subtract the static-sky median, mask static stars (`> 4σ`, `9 × 9` dilated) and `0x03` DQ pixels, apply a normalized Gaussian PSF matched filter, and evaluate `308` retrograde velocity trials (`vx ∈ [-1.50, -0.20] "/hr`, `vy ∈ [-0.60, +0.18] "/hr`) via trimmed-mean stacking. Every `≥ 7.5σ` split-half-verified (`≥ 4.0σ` per half) peak is projected backward `5.59 hr` (between frame-0 epochs; `~9.6 hr` total elapsed span) into an independent `24`-frame `F106` stack (`3.79 hr` baseline), requiring `F106 ≥ 6.0σ` and `≥ 3.5σ` per half. Rejecting 1 static residual (`GPU-wfi06-03`, `v ≈ +0.02 "/hr`) yields **17 visually verified dual-filter KBOs**.

To eliminate integer-roll PSF smearing, peak clipping, and zero-fill masking biases, all 17 KBOs are then re-measured using per-frame `gwcs.invert()` sub-pixel bilinear resampling with `NaN`-preserved star/DQ masks and `NaN`-aware `3σ`-clipped means across both full `24`-frame stacks and **four independent 12-frame sub-stacks** (`F106 H1/H2`, `F158 H1/H2`, spanning `7.74–7.92 hr` between sub-stack midpoints). On `GPU-wfi12-01` (= `Roman-K-wfi12-01`), sub-pixel stack photometry (`F106 = 25.04`, `F158 = 25.10`, `Y − H = -0.06`) matches single-frame photometry (`25.00`, `25.06`, `-0.06`) to `0.04 mag` (`0.00 mag` color offset) with `7.3 mas` 4-epoch RMS. Our brightest KBO, `GPU-wfi08-01` (`F106 = 23.35`, `F158 = 23.79 AB`), is independently recovered in `11/11` single exposures over `12.39 hr` (`9.1 mas` RMS), directly measuring `ax = +0.00187 "/hr²` (`r ≈ 44 AU`) and resolving a `~0.5 mag` rotational lightcurve that explains its `Y − H = -0.44` color across the `5.59 hr` filter gap. *(Note: The LaTeX RNAAS submission includes Figure 1 only to comply with RNAAS's 1-figure-or-1-table limit, archiving Table 1 below as `paper/table1_gpu17_kbos.csv`.)*

![Figure 1: 4-epoch sub-pixel sky velocities and near-IR color-magnitude diagram for all 17 GPU shift-and-stack KBOs.](fig1_roman_dataset_k_kbos.png)

**Figure 1.** Left: 4-epoch sub-pixel sky velocities (`7.74–7.92 hr` arc) of all 17 visually verified KBOs across `0.281 deg²`, with exact circular ecliptic prograde rate references at `113.88°` elongation (`35 AU: -0.92`, `45 AU: -0.78`, `65 AU: -0.59 "/hr`). Right: Sub-pixel aperture-corrected `F158` vs. `(F106 − F158)` AB color–magnitude diagram colored by `vx`.

### Table 1. Full-FoV (`0.281 deg²`) Sub-Pixel Refined Dual-Filter Kuiper Belt Catalog

| ID (`trkSub`) | `F106` AB (`SNR`) | `F158` AB (`SNR`) | `Y − H` | `4-ep` `vx, vy` (`"/hr`) | `4-ep` RMS | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `GPU-wfi01-08` (`RGPU01`) | `26.22` (`21.9`) | `26.15` (`22.1`) | `+0.07` | `-0.7692, -0.1575` | `18.7 mas` | Classical KBO |
| `GPU-wfi03-01` (`RGPU02`) | `26.19` (`27.1`) | `26.33` (`22.8`) | `-0.14` | `-0.7699, -0.1989` | `13.7 mas` | Classical KBO |
| `GPU-wfi05-02` (`RGPU03`) | `25.80` (`35.4`) | `25.99` (`27.5`) | `-0.19` | `-0.8039, -0.1755` | `10.4 mas` | Classical KBO |
| `GPU-wfi05-03` (`RGPU04`) | `25.97` (`34.7`) | `26.06` (`30.8`) | `-0.09` | `-0.7969, -0.1960` | `8.9 mas` | Classical KBO |
| `GPU-wfi05-04` (`RGPU05`) | `26.34` (`23.7`) | `26.30` (`25.9`) | `+0.04` | `-0.9025, -0.3276` | `12.2 mas` | `280.2″` from `2020 KO54` |
| `GPU-wfi07-01` (`RGPU06`) | `24.20` (`146.8`) | `24.49` (`96.5`) | `-0.29` | `-0.7989, -0.2081` | `13.2 mas` | Bright Classical KBO |
| `GPU-wfi08-01` (`RGPU07`) | `23.35` (`307.7`) | `23.79` (`218.4`) | `-0.44` | `-0.7968, -0.1894` | `5.4 mas` | Brightest Classical KBO |
| `GPU-wfi08-03` (`RGPU08`) | `26.51` (`22.6`) | `26.74` (`15.9`) | `-0.23` | `-0.7821, -0.1848` | `15.0 mas` | Classical KBO |
| `GPU-wfi09-01` (`RGPU09`) | `25.05` (`68.7`) | `25.47` (`51.9`) | `-0.42` | `-0.7813, -0.1683` | `14.2 mas` | Classical KBO |
| `GPU-wfi09-02` (`RGPU10`) | `24.85` (`86.0`) | `24.97` (`69.3`) | `-0.12` | `-0.8204, -0.1999` | `11.6 mas` | Classical KBO |
| `GPU-wfi12-01` (`RGPU11`*) | `25.04` (`96.5`) | `25.10` (`85.1`) | `-0.06` | `-0.8796, -0.3019` | `7.3 mas` | = `ROMK03` (`12/12` single-frame) |
| `GPU-wfi12-02` (`RGPU12`) | `26.62` (`18.2`) | `26.74` (`15.8`) | `-0.12` | `-0.7692, -0.2144` | `21.5 mas` | Classical KBO |
| `GPU-wfi12-03` (`RGPU13`) | `26.73` (`14.7`) | `26.92` (`12.9`) | `-0.19` | `-0.9807, +0.0321` | `19.4 mas` | Inclined KBO (`~32–36 AU`) |
| `GPU-wfi14-02` (`RGPU14`) | `25.72` (`33.2`) | `25.70` (`33.0`) | `+0.02` | `-0.5648, -0.1306` | `10.3 mas` | Distant TNO candidate (`~65–70 AU`†) |
| `GPU-wfi15-01` (`RGPU15`) | `25.45` (`48.4`) | `25.55` (`46.1`) | `-0.10` | `-0.7876, -0.2396` | `12.0 mas` | Classical KBO |
| `GPU-wfi18-01` (`RGPU16`) | `26.34` (`17.5`) | `26.23` (`23.0`) | `+0.11` | `-0.6877, -0.2130` | `22.4 mas` | Outer Belt (`~50–55 AU`) |
| `GPU-wfi18-03` (`RGPU17`) | `27.15` (`9.0`) | `26.74` (`12.1`) | `+0.41` | `-0.7704, -0.2004` | `24.0 mas` | Faint Classical KBO |

*\*`RGPU11` duplicates `ROMK03` in `Roman_DatasetK_ALL7_ADES.psv` and is omitted from the 64-row (16-object × 4-epoch) `Roman_DatasetK_GPU17_KBO_ADES.psv`. †On a `7.76 hr` arc, an eccentric or inclined closer TNO can mimic the `-0.565 "/hr` circular `~68 AU` sky rate.*

---

## 4. Sensitivity, Novelty Verification, and Caveats

End-to-end dual-filter (`F158` discovery + split-half → `F106` confirmation `5.59 hr` earlier) sensitivity was measured on `wfi12` using empirical `11 × 11` PSFs built from `626` (`F158`) and `584` (`F106`) isolated field stars: five independent time-scrambled null realizations (`5 × 308` velocities × `16.7M` pixels) yielded **0 peaks** (`95%` CL upper limit `< 0.60` non-stationary false alarms/detector; time-scrambling does not test detector-fixed artifacts). Injecting `175` empirical-PSF moving sources (`25/bin` across `25.0–28.0 AB`, `Y − H = 0`, full velocity box, matched within `≤ 2.5 px` and `≤ 0.09 "/hr`) into both cubes yielded end-to-end dual-filter completeness (Wilson 68% CIs) of `96%` `[0.90, 0.99]` (`25.0`), `92%` `[0.85, 0.96]` (`25.5`), `88%` `[0.80, 0.93]` (`26.0`), `80%` `[0.71, 0.87]` (`26.5`), `60%` `[0.50, 0.69]` (`27.0`), `4%` `[0.02, 0.10]` (`27.5`), and `0%` `[0.00, 0.04]` (`28.0 AB`), giving an interpolated **`m_50 = 27.09 AB`** (`27.19 AB` in `F158` discovery alone; excluding human visual vetting). The observed `60.5 deg⁻²` raw KBO density is uncorrected for completeness.

Accounting for Roman's Sun–Earth L2 baseline (`1.41 × 10⁶ km`), we queried JPL `sb_ident` down to **`V < 30`** over `66′ × 66′` (`210` bodies, `3` retrograde: `2003 GP51`, `2017 ER13`, and `2020 KO54`) and computed exact Roman-observer positions via JPL Horizons BCRS (`500@0`, `VEC_CORR='LT+S'`). Zero automated matches (`sep < 60″`) were found; however, live Horizons `QUANTITIES=36` shows `2020 KO54` (`V = 26.3`, `Δ = 27.7 AU`, `v = (-0.895, -0.323) "/hr`) has a `3σ` ephemeris uncertainty of `RA_3sigma = 76,160″` (`21.2°`), `DEC_3sigma = 2,089″` (`34.8′`) on `2026-10-01`, placing `GPU-wfi05-04` (`280.2″`, `Δv = 0.008 "/hr`) deep inside its `3σ` uncertainty region. Fixed `60″` cuts cannot prove faint short-arc KBOs are uncatalogued; all 17 detections are candidate KBO tracklets pending MPC covariance-aware linkage (`MPChecker`/`ITF`/`NEOCP`), official Roman MPC observatory code assignment (replacing placeholder `274`), and ADES schema validation. Code, verification cards, and draft BCRS (`ctr = 0`) ADES files (`Roman_DatasetK_ALL7_ADES.psv`, `88` rows; `Roman_DatasetK_GPU17_KBO_ADES.psv`, `64` rows) are archived at `https://github.com/guilhermevigneron/nasaresearch`.

---

## Acknowledgments

This research uses public Nancy Grace Roman Space Telescope Commissioning Dataset K observations (PID `1083`) obtained from the Mikulski Archive for Space Telescopes (MAST) at the Space Telescope Science Institute. Generative AI tools (Google Antigravity / Gemini) were used under human supervision to assist with pipeline code development, data formatting, and manuscript editing. All scientific analysis, verification, and final manuscript content are the sole responsibility of the author.

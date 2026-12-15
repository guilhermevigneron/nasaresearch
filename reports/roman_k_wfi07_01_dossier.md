# Discovery Dossier: `Roman-K-wfi07-01`
**Candidate Uncatalogued Inclined Outer-Belt / Hilda / Jupiter Trojan in Nancy Grace Roman Space Telescope Commissioning Data**

![15-Epoch Multi-Filter Discovery & Recovery Grid](../candidates/track_a_asteroids/Roman_K_wfi07_01_15epoch_dossier.png)

---

## 1. Executive Summary

| Property | Measured Value |
| :--- | :--- |
| **Internal ID / MPC Tracklet Sub** | `Roman-K-wfi07-01` (`ROMK01`) |
| **Observatory & Instrument** | NASA Nancy Grace Roman Space Telescope — WFI Detector `wfi07` |
| **MAST Program / Dataset** | PID `1083` (**Dataset K: Ecliptic-Plane Moving-Object Study**, released Dec 7, 2026) |
| **Observation Arc** | `2026-09-30 17:19:43 UT` → `2026-10-01 06:08:59 UT` (**`12.82 hours`**, `15/15` clean detections) |
| **Calibrated Photometry (AB)** | `F146 = 23.49 ± 0.19` (`n = 7`), `F106 = 23.60 ± 0.12` (`n = 4`), `F158 = 23.68 ± 0.16` (`n = 4`) *(calibrated via `dm.meta.photometry.conversion_megajanskys` & `pixel_area`)* |
| **Discovery Position (`t₀`)** | `RA = 303.397158°` (`20h 13m 35.32s`), `Dec = -20.112117°` (`-20° 06' 43.6"`) at `MJD 61313.722025` |
| **Sky-Plane Velocity (`t₀`)** | `d(RA cos Dec)/dt = +1.7539 "/hr`, `dDec/dt = -1.3817 "/hr` (`v = 2.233 "/hr`) |
| **Measured Orbital Curvature** | `d²(RA cos Dec)/dt² = +0.02352 "/hr²`, `d²Dec/dt² = +0.00566 "/hr²` |
| **15-Epoch Astrometric RMS** | **`11.7 mas`** (2D raw RMS; `13.1 mas` DOF-adjusted for 6 fitted parameters) |
| **Inferred Heliocentric Distance** | **`r ≈ 4.5–5.2 AU`** (`Δ ≈ 4.0–4.7 AU`; inclined Hilda / Jupiter Trojan / outer-belt class, `F106 - F158 = -0.08 ± 0.20`, `H ≈ 17.0`, diameter `~2–3 km`) |
| **L2-Aware NASA/JPL Novelty Check** | **0 matches** (`two-pass` exact N-body over `42′ × 42′` box centered on Earth→L2 geo-corrected position, `V < 25.5`, `89` objects checked; closest velocity candidate is `508.7″` away after L2 parallax correction and off by `2.36″/hr`) |

---

## 2. Five-Gate Scientific Rigor Verification

- **Gate 1 — Detector & Instrumental Artifacts (PASSED):**
  - Detected in **15 out of 15** independent calibrated `_cal.asdf` exposures across **three different optical filters** (`F146`, `F106`, `F158`) with clean, round point-source PSF (`SNR = 30–212`).
  - Marches smoothly across `232` Roman WFI pixels in X (`306.89 → 538.9`) and `119` pixels in Y (`2450.83 → 2570.2`) while static field stars stay fixed to `< 0.04` pixels.
  - Preserving `JUMP_DET` (`bit 2 = 0x04`) while masking `DO_NOT_USE | SATURATED` (`0x03`) prevented Roman's up-the-ramp cosmic-ray filter from erasing the moving object.
- **Gate 2 — Crowding & Blend Check (PASSED):**
  - Clean isolated trajectory across 14/15 exposures; passes ~10 pixels (`1.1"`) east of a static field star at `+8.78h` (`F158`) without centroid contamination (`4.3 mas` residual).
- **Gate 3 — L2-Parallax-Aware Known-Object Novelty Check (PASSED):**
  - Verified reproducibly in `src/track_a_l2_jpl_check.py` (output: `./track_a_l2_jpl_verification.json`):
    - Computed exact Earth→Roman L2 baseline (`1.406M km`) from `astropy` BCRS Earth position vs. `dm.meta.ephemeris` (`ICRS/BCRS`), giving expected L2 parallax `(-303.1″, -5.3″)` at `Δ = 4.3 AU`.
    - Queried **NASA/JPL Small-Body Identification API** (`two-pass=true`, `21′` half-width = `42′ × 42′` box, `V < 25.5`) centered at the geocentric-corrected position: `89` known objects returned; **0** match position and velocity after L2 parallax shift (closest velocity object `(2018 BW45)` is `508.7″` away and off by `2.36″/hr`).
- **Gate 4 — Physical Orbit & Photometry Consistency (PASSED):**
  - At solar elongation `114.43°` (`r_Roman = 1.00804 AU`, BCRS), a circular prograde orbit at **`r ≈ 4.6–5.0 AU`** predicts **both** `vx ≈ +1.75 "/hr` **and** `ax ≈ +0.022 "/hr²`, matching our 15-epoch measurements (`vx = +1.754 "/hr`, `ax = +0.0235 "/hr²`) simultaneously.
  - Properly calibrated via `dm.meta.photometry.conversion_megajanskys` (`F146: 0.2023`, `F106: 0.6327`, `F158: 0.6062 MJy/sr per DN/s`) and `pixel_area` (`2.7846e-13 sr`), all three filters agree cleanly within `0.1–0.2 mag` (`23.49–23.68 AB`).
- **Gate 5 — Reproducible Products & Registration Path (READY):**
  - MPC ADES PSV (`ctr = 0` Solar System Barycenter, filter-specific `band` = `w`/`Y`/`H`, measured per-epoch `rmsRA`/`rmsDec`/`rmsMag`): `./Roman_K_wfi07_01_ADES.psv`
  - Machine-readable 15-epoch dossier JSON: `./Roman_K_wfi07_01_dossier.json`
  - **Before official MPC submission:** Confirm Roman's assigned official MPC observatory code (`stn`, placeholder `274` in draft) and run a final check against MPC's `MPChecker` / `Isolated Tracklet File (ITF)`.

---

## 3. Complete 15-Epoch Calibrated Astrometry & Photometry Table

| Filter | MPC Band | UTC Mid-Exposure | `Δt` (hr) | RA (deg, ICRS) | Dec (deg, ICRS) | Residual (mas) | AB Mag | Peak SNR |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `F146` | `w` | `2026-09-30T17:19:42.93Z` | `+0.00` | `303.397158` | `-20.112117` | `4.1` | `23.54` | `93.3` |
| `F146` | `w` | `2026-09-30T17:30:02.45Z` | `+0.17` | `303.397250` | `-20.112181` | `8.3` | `23.83` | `98.5` |
| `F146` | `w` | `2026-09-30T17:35:12.21Z` | `+0.26` | `303.397296` | `-20.112217` | `12.7` | `23.61` | `117.8` |
| `F146` | `w` | `2026-09-30T17:45:31.74Z` | `+0.43` | `303.397381` | `-20.112284` | `11.6` | `23.18` | `212.4` |
| `F146` | `w` | `2026-09-30T17:50:41.50Z` | `+0.52` | `303.397427` | `-20.112308` | `22.8` | `23.34` | `149.9` |
| `F146` | `w` | `2026-09-30T18:11:20.55Z` | `+0.86` | `303.397601` | `-20.112448` | `24.2` | `23.43` | `191.5` |
| `F146` | `w` | `2026-09-30T18:16:30.31Z` | `+0.95` | `303.397655` | `-20.112480` | `7.9` | `23.49` | `110.9` |
| `F106` | `Y` | `2026-09-30T20:20:32.93Z` | `+3.01` | `303.398753` | `-20.113267` | `3.5` | `23.76` | `29.8` |
| `F106` | `Y` | `2026-09-30T21:43:09.13Z` | `+4.39` | `303.399504` | `-20.113783` | `11.5` | `23.52` | `65.8` |
| `F106` | `Y` | `2026-09-30T23:00:35.56Z` | `+5.68` | `303.400222` | `-20.114272` | `13.2` | `23.68` | `43.9` |
| `F106` | `Y` | `2026-10-01T00:18:02.00Z` | `+6.97` | `303.400944` | `-20.114756` | `7.2` | `23.48` | `100.6` |
| `F158` | `H` | `2026-10-01T02:06:20.38Z` | `+8.78` | `303.401980` | `-20.115426` | `4.3` | `23.64` | `36.2` |
| `F158` | `H` | `2026-10-01T03:28:56.58Z` | `+10.15` | `303.402783` | `-20.115931` | `8.6` | `23.53` | `78.1` |
| `F158` | `H` | `2026-10-01T04:46:23.01Z` | `+11.44` | `303.403552` | `-20.116405` | `4.0` | `23.73` | `59.8` |
| `F158` | `H` | `2026-10-01T06:08:59.21Z` | `+12.82` | `303.404384` | `-20.116909` | `4.9` | `23.96` | `40.7` |

# nasaresearch Workspace Rules

## Release & Archive Workflow
- After every committed change to `main`, create a clean zip snapshot in the repository root using:
  ```bash
  git archive --format=zip --prefix=nasaresearch/ -o nasaresearch_$(date +%Y%m%d)_$(git rev-parse --short HEAD).zip HEAD
  ```
- Keep `*.zip` in `.gitignore` so local archive snapshots never dirty the working tree.

## Scientific & Data-Integrity Guardrails (Roman Space Telescope)
- Apply `dq & 0x03` (`DO_NOT_USE | SATURATED`) with `NaN`-safe centroiding and `NaN`-preserved masking (never zero-fill masked pixels in photometry stacks); do not mask `JUMP_DET` (`0x04`) for moving objects.
- Compute exposure midpoints explicitly in `.utc` from `0.5 * (start_time + end_time)`.
- Calibrate flux via `dm.meta.photometry.conversion_megajanskys * pixel_area` and apply empirical filter-specific PSF aperture corrections (`r = 2.5 -> 10 px`).
- Use `ctr = 0` (`ICRS/BCRS`) with filter-specific ADES band codes (`F146->w`, `F106->Y`, `F158->H`) and complete ADES header blocks (`# submitter`, `# observers`, `# measurers`, `# telescope`).
- Run novelty checks using each object's own Roman epoch BCRS vector and per-object JPL Horizons BCRS (`500@0`, `VEC_CORR='LT+S'`, `vmag-lim=30`) vectors; never treat geocentric `500` queries or single-distance parallax approximations as decisive.

## Repo Privacy & Reporting Tone
- Never commit private LAN IPs, private hostnames, or local `/home/...` paths into `README.md`, `DISCOVERY_REPORT.md`, `AGENTS.md`, or `paper/`.
- Keep report and manuscript language neutral; refer to single-night, single-site detections as candidate tracklets pending MPC `MPChecker`/`ITF`/`NEOCP` cross-checks and multi-night linkage.

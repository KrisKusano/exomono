# TIC 379582440.01 — Zenodo Reproducibility Bundle

**Target:** TIC 379582440 (Gaia DR4 `4286388017255480192`)  
**Classification:** Vetted Hot-Jupiter Transiting Planet Candidate
**Companion Manuscript:** *TIC 379582440.01: A Hot-Jupiter Transiting Planet Candidate Confirmed Jointly with Gaia DR4 Epoch Photometry and TESS* (*Research Notes of the AAS*, submitted/in prep.)

## Contents

- `reproduce_tic379582440.py` — Offline-reproducible script that runs the joint TESS Sector 80 QLP (`1.75 px`) + Gaia DR4 $G$-band MCMC (`emcee`), per-transit locally detrended `TESScut` DIA, Gaia DR4 RVS mass-limit inversion, and 13-scenario Bayesian FPP/NFPP analysis.
- `tic_379582440_validation_report.json` — Frozen canonical validation report with all fitted and derived posteriors, convergence diagnostics, and vetting metrics.
- `tic_379582440_parameters_table.csv` — Machine-readable summary table of stellar, orbital, transit, and vetting parameters.
- `tic_379582440_rnaas_figure.pdf` / `.png` — Publication 4-panel figure (Figure 1 of the RNAAS manuscript).
- `data/` — Frozen raw input arrays and catalog snapshots (`tic379582440_qlp_s80_full.npz`, `tic379582440_gaia_epoch_phot.npz`, `tic379582440_tesscut_s80.npz`, `tic379582440_supplement.json`, `tic379582440_live_snapshot.json`).

## Reproduction Instructions

From the repository root (with Python 3.12+ and `emcee`, `numpy`, `scipy`, `matplotlib`, `pydantic`, `absl-py` installed):

```bash
python artifacts/validation/tic_379582440/zenodo_bundle/reproduce_tic379582440.py
```

All random seeds are fixed (`seed=42`) so the MCMC posterior summary, DIA diagnostics, CSV parameter table, and publication figure reproduce deterministically.

## Zenodo Upload Checklist
1. Zip the contents of `zenodo_bundle/` (or upload individual files) to [zenodo.org](https://zenodo.org) as a **Dataset / Software** record (CC-BY-4.0 / MIT).
2. Reserve/mint the Zenodo DOI before submitting the RNAAS manuscript.
3. Replace `[Zenodo DOI]` (2 occurrences) in `manuscript/tic_379582440_rnaas.tex` with your minted DOI.

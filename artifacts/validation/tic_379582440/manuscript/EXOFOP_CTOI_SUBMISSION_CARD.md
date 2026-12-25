# ExoFOP-TESS cTOI Submission & Collaborator Outreach Card: TIC 379582440.01

## 1. ExoFOP-TESS Published Candidate Upload Fields
*(Submit via ExoFOP-TESS "Published Candidate Upload Request" after RNAAS publication)*

| ExoFOP Field | Exact Value | Uncertainty | Notes |
| :--- | :--- | :--- | :--- |
| **TIC ID** | `379582440` | — | Gaia DR4 `4286388017255480192` |
| **Epoch ($T_0$, BJD)** | `2460493.07310` | `0.00332` | `3493.07310 ± 0.00332` BTJD (`BJD - 2457000`) |
| **Period ($P$, days)** | `2.7558714` | `0.0000040` | Joint Gaia DR4 + TESS S80 (1,221 cycles / 9.82 yr) |
| **Duration ($T_{14}$, hours)** | `3.44` | `0.15` | `+0.15 / -0.14` hr from joint MCMC |
| **Depth (ppm)** | `7902` | `539` | Undiluted $k^2$; Gaia $G$-band = `8720 ± 295` ppm; TESS QLP 1.75 px raw = `6549` ppm |
| **Planet Radius ($R_\oplus$)** | `13.04` | `0.78` | `1.16 ± 0.07 R_J` (`R_J = 11.209 R_earth`) |
| **Discovery Source** | `Gaia DR4 + TESS QLP` | — | `gaiadr4.vari_planetary_transit` + TESS S80 QLP |
| **Reference URL** | *(Insert RNAAS DOI URL)* | — | Also attach `tic_379582440_rnaas_figure.png` |
| **Initial Note** | *Hot-Jupiter candidate ($R_p = 1.16 \pm 0.07\,R_J$, $P = 2.7558714\,$d) independently confirmed in TESS S80 QLP and Gaia DR4 $G$-band epoch photometry (SNR = 29.6, zero Gaia neighbors $<2.93''$). Gaia DR4 RVS excludes $>60\,M_J$ stellar EBs. Needs SG3 speckle/AO and SG4 PRV follow-up.* | — | — |

---

## 2. Short Collaborator Outreach Summary (For TFOP SG1 / SG3 / SG4)
If you share the manuscript with an academic collaborator or TFOP observer before or after RNAAS submission, highlight these four facts:
1. **Locked ephemeris:** $P = 2.7558714 \pm 0.0000040\,$d (9.8-year Gaia DR4 → TESS baseline) means transit predictions in 2027 have `< 5 min` timing uncertainty — zero risk of losing the ephemeris.
2. **No $>2''$ blend risk:** Gaia DR4 $G$-band epoch photometry (`0.7" × 2.1"` window) detects the transit on-target at `SNR = 29.6` with zero resolved Gaia neighbors within `2.93"`.
3. **Not a stellar EB:** Gaia DR4 has `RUWE = 0.956`, zero `nss_two_body_orbit` solutions, `rv_assumed_sb2 = False`, and `RV = -31.64 ± 1.07 km/s` over 37 transits ($M_2 \sin i \lesssim 60\,M_J$).
4. **Clear follow-up target:** $V = 12.99$, $G = 12.93$, $\delta = +6.65^\circ$ (accessible from both hemispheres), expected planetary RV semi-amplitude $K_1 \approx 120\,\mathrm{m\,s}^{-1}$ for a $1\,M_J$ planet — ideal for a few recon/PRV epochs (e.g., TRES, CHIRON, NEID, HARPS) + speckle imaging.

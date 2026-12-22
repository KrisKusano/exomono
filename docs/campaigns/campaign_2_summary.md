# ExoMono Campaign 2 Summary (Discovery-Scale Sweep: 4,150 Stars)

**Date:** December 2026  
**Pipeline Revision:** PR #22 (Campaign 2 Vetting Hardening: stellar-rotation guard, gap/ramp guard, scale-invariant red-noise SNR floor) + 16-cone Northern/Southern CVZ Mode B scaling (`pilot_b.py`), executed at `--workers=16`.

---

## 1. Campaign 2 Throughput & Yield

| Stage | Selection Strategy | Targets Scanned | TESS LCs Scanned | Raw Dip Hits | Non-`FAIL` Survivors | Blinded Neon `CANDIDATE` | Post-Deep-Dive Surviving Candidates |
|---|---|---:|---:|---:|---:|---:|---:|
| **Mode A** (`pilot_a`) | 5,400 Gaia DR4 orbits → 468 edge-on prob-pass | 390 | 916 | 395 | 8 | 0 | 0 |
| **Mode C** (`pilot_c`) | 1,800 Gaia DR4 + HGCA astrometric accelerators | 1,760 | 4,054 | 2,241 | 79 | 6 | **2** (`TIC 236062374`, `TIC 174196657`) |
| **Mode B** (`pilot_b`) | 2,000 bright Northern + Southern CVZ dwarfs (`T ≤ 11`, `log g ≥ 3.5`) | 2,000 | 7,891 | 12,326 | 5 | 2 | **1** (`TIC 232612846`, needs TPF check) + **1** novel periodic EB (`TIC 233618585`) |
| **Total** | | **4,150** | **12,861** | **14,962** | **92** | **8** | **3** (`2` strong + `1` pending TPF) + **1** novel periodic EB |

- **Vetting hardening impact:** Non-`FAIL` survivor rate dropped **7.6×** compared to Campaign 1 (`16.9%` → `2.2%` per star) while scaling target volume **5.7×**.
- **Mode B CCD-coincidence impact:** `11,986 / 12,326 (97.2%)` raw FFI triggers were eliminated immediately by real `(camera, ccd)` coincidence.
- **Blinded LLM audit integrity:** `92 / 92` blinded survivors audited by isolated Gemini Neon (Medium) subagents passed automated numeric citation grounding (`0` quarantined: `8 CANDIDATE_FOR_HUMAN_REVIEW`, `59 HOLD_NEED_DATA`, `25 REJECT`).

---

## 2. Top Campaign 2 Candidates — Expanded Follow-Up Results

Expanded follow-up (SkyBoT retry, ExoFOP-TESS metadata, Gaia DR4 host/NSS astrometry, TPF `5×5` pixel difference matrices, and `1×1 / 3×3 / 5×5` multi-aperture depth stability):

| Rank | Candidate ID | Mode | Host | Sector / `t0` (BTJD) | Dur (hr) | Depth (ppm) | SNR | Multi-Aperture (`1×1 / 3×3 / 5×5` ppm) | Final Follow-Up Verdict |
|---:|---|---|---|---|---:|---:|---:|---|---|
| **1** | `modec_tic236062374_s15_t1731.69` | Mode C | `T=10.22` G-dwarf (`5875 K, 1.11 R☉`, **`RUWE=12.47`**, `JerkColour sig=769`) | S15 / `1731.690` | **25.7** | 1,708 | **18.1** | `-4,163` / **`+1,715`** / **`+1,824`** | **SOLE SURVIVING CANDIDATE:** Real net flux loss (sky ring `+0.19 e-/s`, SkyBoT `PASS`, centroid `0.60σ`, isolated across 4 sectors, virgin ExoFOP). High `RUWE=12.47` + horizontal pixel dipole imply either a **long-period circumbinary/S-type planet** or a **diluted hierarchical triple eclipse** — warrants speckle imaging + RV spectroscopy. |
| **2** | `modec_tic174196657_s17_t1772.25` | Mode C | `T=11.24` K/G-dwarf (`5434 K, 0.91 R☉`, `JerkColour sig=243`) | S17 / `1772.252` | 4.4 | 2,966 | 12.4 | `+519` / `+3,384` / `+5,165` | **FALSIFIED (Sky-Background Artifact):** Uniform `+1.0` to `+2.8 e-/s` drop across all 25 pixels including empty sky corners (`outer_ring = -1.54 e-/s`). |
| **3** | `modeb_tic232612846_s16_t1762.66` | Mode B | `T=10.44` G-dwarf (`5629 K, 0.85 R☉, RUWE=1.10`) | S16 / `1762.659` | 6.85 | 3,869 | 16.6 | `+3,991` / **`-105`** / `+1,250` | **FALSIFIED (Pointing-Jitter Dipole):** Vertical dipole across core pixels (`-6.84` vs `+8.05 e-/s`); `3×3` aperture sum is `-105 ppm` (no net transit dip). |

### Other 5 `CANDIDATE_FOR_HUMAN_REVIEW` Dispositions
- `modeb_tic233618585_s16_t1758.90`: Real razor-sharp `4.4 hr`, `2,267 ppm` eclipse, confirmed by S16–S17 multi-sector check to be an **uncataloged periodic EB** (`P = 9.364 d` / `18.73 d`, alternating `2,202` / `1,111 ppm` eclipses).
- `modec_tic96586580_s87_t3677.39` & `modec_tic416348946_s59_t2924.75`: Falsified visually (continuous `FLAG_STRAYLIGHT` quality-flag windows).
- `modec_tic331507855_s17_t1786.83` & `modec_tic5849443_s63_t3033.57`: Falsified visually (orbit-end Earth-shine ramp and noisy gap-adjacent trough).

---

## 3. Mode B 2,000-Star Engineering Completeness Grid (4–48 hr)

Measured across 40 representative real CVZ light curves at baseline `min_snr_blind = 7.0` with `n_trials_per_cell = 5` (binomial 1σ uncertainty `±22%` at `50%` completeness; `calibrated_min_snr_blind = 13.78`, empirical inverted-LC FAR `= 0.025 / star` above calibrated threshold):

![Campaign 2 Mode B 4-48h Completeness Grid](./campaign_2_completeness.png)

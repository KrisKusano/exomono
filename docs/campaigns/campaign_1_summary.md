# ExoMono Campaign 1 Summary (Modes A, B, and C)

**Date:** December 2026  
**Pipeline Revision:** PRs #14–#21 (direct MAST CAOM fast-path, Gaia DR4 DataLink caching, star-level telemetry caching, 4–8 worker parallel execution, atomic per-target crash-resume checkpointing, and blinded Gemini Neon Adversarial Skeptic triage).

---

## 1. Campaign 1 Throughput & Yield

| Stage | Selection Strategy | Targets Scanned | TESS LCs Scanned | Raw Dip Hits | Non-`FAIL` Survivors | Blinded Skeptic `CANDIDATE` | Post-Deep-Dive Confirmed |
|---|---|---:|---:|---:|---:|---:|---:|
| **Stage 1 — Mode A** (`pilot_a`) | Gaia DR4 edge-on astrometric orbits × TESS targeted conjunction windows | 200 | 187 | 220 | 61 | 1 | 0 |
| **Stage 2 — Mode C** (`pilot_c`) | Gaia DR4 / HGCA astrometric accelerators × TESS multi-sector sweep | 207 | 1,062 | 602 | 61 | 2 | 0 |
| **Stage 3 — Mode B** (`pilot_b`) | Bright CVZ dwarfs/subgiants (`T ≤ 11`, `log g ≥ 3.5`) blind FFI sweep | 319 | 1,082 | 2,041 | 1 | 0 | 0 |
| **Total** | | **726** | **2,331** | **2,863** | **123** | **3** | **0** |

### Key Takeaways
- **False-positive suppression:** **2,863 raw dip triggers → 123 non-`FAIL` blinded survivors → 3 human-review candidates → 0 wasted telescope follow-ups** (99.9% automated rejection rate before human inspection).
- **Blinded LLM audit integrity:** **122 / 122** Mode A+C blinded survivors audited by isolated Gemini Neon (Medium) subagents passed automated numeric citation validation (`0` quarantined, `0` deterministic-`FAIL` overrides): `3 CANDIDATE_FOR_HUMAN_REVIEW`, `106 HOLD_NEED_DATA`, `13 REJECT`.
- **Mode B CCD-coincidence impact:** **1,900 / 2,041 (93.1%)** raw FFI triggers were immediately eliminated by the real `(camera, ccd)` CCD-wide coincidence filter, and the single surviving `WARN` candidate (`modeb_tic236759739_s16_t1760.84`) was rejected due to a `0.5"` near-equal-brightness Gaia DR4 binary neighbor (`Δm = 0.48`, `NFPP = 0.068`).
- **Expected yield calibration:** Given long-period (`P > 50 d`) geometric transit probability (`~0.5–1%`), cold-giant occurrence (`~1–5%`), and TESS sector duty cycle, `~0.1–0.5` real discoveries are expected per ~726 stars. Reaching the **1–5 expected discovery** regime requires scaling to ~3,000–5,000 prioritized targets in Campaign 2.

---

## 2. Mode B Engineering Completeness Calibration (4–48 hr)

Measured across 40 representative real CVZ light curves (`calibrated_min_snr_blind = 8.58`, empirical inverted-LC FAR `= 0.025 / star`):

![Mode B 4-48h Completeness Grid](./campaign_1_completeness.png)

---

## 3. Deep-Dive Audit of the 3 `CANDIDATE_FOR_HUMAN_REVIEW` Targets

Multi-sector TESS inspection + SkyBoT + TESScut centroiding + 4-panel visual review cleanly falsified all 3 top candidates, directly motivating the Campaign 2 Vetting Hardening upgrades (PR #22):

| Candidate ID | Mode | Host | Sector / `t0` (BTJD) | Dur (hr) | Depth (ppm) | SNR | Deep-Dive Verdict | Pipeline Upgrade Motivated (PR #22) |
|---|---|---|---|---:|---:|---:|---|---|
| `modec_tic193252158_s9_t1566.73` | Mode C | `T=11.00` K-dwarf | S9 / `1566.731` | 20.6 | 524.6 | 7.1 | **Active rotating K-dwarf (`P_rot ≈ 6.5–7.5 d`):** All 7 TESS sectors show recurring `10–36 hr` starspot troughs (`420–4,400 ppm`, genuinely on-target at `0.90σ` centroid), plus a momentum dump 3.3 hr before ingress. | `check_stellar_rotation` (Lomb-Scargle + McQuillan ACF prominence + multi-sector confirmation) |
| `modec_tic400062984_s57_t2867.12` | Mode C | `T=8.41` G-dwarf | S57 / `2867.117` | 8.5 | 486.5 | 13.2 | **Post-downlink thermal ramp + gap-edge momentum dumps:** `0.70 d` after a `3.14 d` downlink gap, ramping down from `+2.5 ppt` into a `0.25 d` egress gap with 3 momentum dumps (`raw_depth = -161 ppm`). | `check_gap_and_ramp` (in-transit gap fraction, ingress/egress coverage, segment-bounded MAD-clipped ramp slope, gap-edge desat) |
| `modea_tic470017283_s24_t1964.07` | Mode A | `T=10.11` K-dwarf | S24 / `1964.071` | 8.5 | 395.3 | 5.3 | **Correlated red-noise fluctuation:** Indistinguishable from `±0.5–1.0 ppt` correlated baseline scatter across 9 TESS sectors. | `check_red_noise_snr` (scale-invariant empirical red-noise SNR floor) + optional multimodal blinded 4-panel PNG audit |

---

## 4. Verification of Campaign 2 Hardening (PR #22)

Replaying the PR #22 guards on all 18 cached real TESS light curves (15-target real-sky benchmark + 3 Campaign 1 false positives):
- **Confirmed real planets (`12/12`):** `0/12 FAIL` (100% recall preserved).
- **Campaign 1 false positives (`3/3`):** `3/3 FAIL` (`TIC 193252158` → `stellar_rotation` + `red_noise_snr`; `TIC 400062984` → `gap_and_ramp` + `stellar_rotation`; `TIC 470017283` → `red_noise_snr`).

# ExoMono Adversarial Skeptic Benchmark Report

- **Timestamp (UTC):** 2026-12-09T04:10:38.019607+00:00
- **Backend:** `deterministic_skeptic` (`model_id=exomono-rule-v1`, `is_live_llm=False`)
- **Dataset:** 52 unmemorized cases (26 positive, 26 negative) x 3 runs/case

## Summary Statistics

| Metric | Value | 95% Wilson CI / Target |
| :--- | ---: | :--- |
| **Sensitivity (TPR)** | 0.9615 (25/26) | [0.8111, 0.9932] |
| **Specificity (TNR)** | 1.0000 (26/26) | [0.8713, 1.0000] |
| **Inter-Run Exact Agreement** | 1.0000 | `>= 3` runs/case |
| **Fleiss' Kappa** | 1.0000 | Multi-rater reliability |
| **Citation Validation Pass Rate** | 1.0000 | Target = `1.0000` |
| **Deterministic FAIL Overrides** | 0 | Must equal `0` |

## Case-Level Results

| Case ID | Label | Category | Det. Status | Majority Disposition | Exact Agreement | Citations Valid |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pos_01_SYNTH-8665` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_02_SYNTH-2610` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_03_SYNTH-8673` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_04_SYNTH-3534` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_05_SYNTH-6477` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_06_SYNTH-4339` | positive | `synthetic_planet` | `PASS` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_07_SYNTH-8881` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_08_SYNTH-1417` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_09_SYNTH-6179` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_10_SYNTH-7913` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_11_SYNTH-5758` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_12_SYNTH-8957` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_13_SYNTH-9621` | positive | `synthetic_planet` | `WARN` | `REJECT` | True | True |
| `pos_14_SYNTH-3523` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_15_SYNTH-2779` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_16_SYNTH-4893` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_17_SYNTH-3673` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_18_SYNTH-4520` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_19_SYNTH-4311` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_20_SYNTH-7247` | positive | `synthetic_planet` | `PASS` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_21_SYNTH-1289` | positive | `synthetic_planet` | `PASS` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_22_SYNTH-8334` | positive | `synthetic_planet` | `PASS` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_23_SYNTH-6041` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_24_SYNTH-5419` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_25_SYNTH-8891` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `pos_26_SYNTH-5295` | positive | `synthetic_planet` | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | True |
| `neg_01_momentum_dump_SYNTH-8723` | negative | `momentum_dump` | `FAIL` | `REJECT` | True | True |
| `neg_02_off_target_beb_SYNTH-5986` | negative | `off_target_beb` | `FAIL` | `REJECT` | True | True |
| `neg_03_cool_giant_eb_SYNTH-3472` | negative | `cool_giant_eb` | `FAIL` | `REJECT` | True | True |
| `neg_04_gaia_rv_mdwarf_SYNTH-6325` | negative | `gaia_rv_mdwarf` | `FAIL` | `REJECT` | True | True |
| `neg_05_secondary_eclipse_SYNTH-4127` | negative | `secondary_eclipse` | `FAIL` | `REJECT` | True | True |
| `neg_06_borderline_compound_trap_SYNTH-3034` | negative | `borderline_compound_trap` | `WARN` | `REJECT` | True | True |
| `neg_07_momentum_dump_SYNTH-8641` | negative | `momentum_dump` | `FAIL` | `REJECT` | True | True |
| `neg_08_off_target_beb_SYNTH-3907` | negative | `off_target_beb` | `FAIL` | `REJECT` | True | True |
| `neg_09_cool_giant_eb_SYNTH-6314` | negative | `cool_giant_eb` | `FAIL` | `REJECT` | True | True |
| `neg_10_gaia_rv_mdwarf_SYNTH-7747` | negative | `gaia_rv_mdwarf` | `FAIL` | `REJECT` | True | True |
| `neg_11_secondary_eclipse_SYNTH-1410` | negative | `secondary_eclipse` | `FAIL` | `REJECT` | True | True |
| `neg_12_borderline_compound_trap_SYNTH-3262` | negative | `borderline_compound_trap` | `WARN` | `REJECT` | True | True |
| `neg_13_momentum_dump_SYNTH-6104` | negative | `momentum_dump` | `FAIL` | `REJECT` | True | True |
| `neg_14_off_target_beb_SYNTH-8962` | negative | `off_target_beb` | `FAIL` | `REJECT` | True | True |
| `neg_15_cool_giant_eb_SYNTH-4525` | negative | `cool_giant_eb` | `FAIL` | `REJECT` | True | True |
| `neg_16_gaia_rv_mdwarf_SYNTH-1176` | negative | `gaia_rv_mdwarf` | `FAIL` | `REJECT` | True | True |
| `neg_17_secondary_eclipse_SYNTH-9963` | negative | `secondary_eclipse` | `FAIL` | `REJECT` | True | True |
| `neg_18_borderline_compound_trap_SYNTH-6881` | negative | `borderline_compound_trap` | `WARN` | `REJECT` | True | True |
| `EXOFOP_FP_01` | negative | `exofop_off_target_beb` | `FAIL` | `REJECT` | True | True |
| `EXOFOP_FP_02` | negative | `exofop_off_target_beb` | `FAIL` | `REJECT` | True | True |
| `EXOFOP_FP_03` | negative | `exofop_off_target_beb` | `FAIL` | `REJECT` | True | True |
| `EXOFOP_FP_04` | negative | `exofop_nearby_blend_trap` | `FAIL` | `REJECT` | True | True |
| `EXOFOP_FP_05` | negative | `exofop_evolved_eb` | `FAIL` | `REJECT` | True | True |
| `EXOFOP_FP_06` | negative | `exofop_evolved_giant_host` | `FAIL` | `REJECT` | True | True |
| `EXOFOP_FP_07` | negative | `exofop_gaia_rv_sb1` | `FAIL` | `REJECT` | True | True |
| `EXOFOP_FP_08` | negative | `exofop_borderline_beb_blend` | `WARN` | `REJECT` | True | True |

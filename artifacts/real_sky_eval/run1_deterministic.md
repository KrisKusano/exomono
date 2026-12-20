# ExoMono Real-Sky Evaluation — Run 1 (Deterministic / Non-LLM)

- **Targets Evaluated:** 15 (`12` positive OK, `3` negative OK)
- **Blind Detection Recall (Positives, SNR >= 7.0):** 12/12
- **Blind Detection Recall (Positives, SNR >= 5.0):** 12/12
- **Deterministic Skeptic Strict TPR (`CANDIDATE`):** 7/12
- **Deterministic Skeptic Survival (`CANDIDATE` or `HOLD`):** 10/12
- **Deterministic Skeptic Negative Rejection (`REJECT`):** 2/3 (Non-Candidate TNR: 2/3)

| ID | Target | Tier | Label | Sec | Blind 7σ | SNR | Vet Status | FAIL Checks | Det Skeptic | Raw Novelty |
| :--- | :--- | :--- | :--- | ---: | :---: | ---: | :--- | :--- | :--- | :--- |
| `eval_01` | TOI-6692 b (`TIC 324609409`) | Tier 1: Monotransit Giant | positive | 39 | YES | 43.6 | `WARN` | — | `CANDIDATE_FOR_HUMAN_REVIEW` | `KNOWN_PLANET` |
| `eval_02` | TOI-4465 b (`TIC 157236902`) | Tier 1: Monotransit Giant | positive | 40 | YES | 83.1 | `WARN` | — | `CANDIDATE_FOR_HUMAN_REVIEW` | `KNOWN_PLANET` |
| `eval_03` | TOI-5542 b (`TIC 466206508`) | Tier 1: Monotransit Giant | positive | 27 | YES | 55.7 | `FAIL` | gaia_epoch_rv | `REJECT` | `KNOWN_PLANET` |
| `eval_04` | TOI-2447 b (`TIC 1167538`) | Tier 1: Monotransit Giant | positive | 31 | YES | 105.0 | `WARN` | — | `CANDIDATE_FOR_HUMAN_REVIEW` | `KNOWN_PLANET` |
| `eval_05` | TOI-4633 c (`TIC 307958020`) | Tier 2: Hard Edge Case | positive | 20 | YES | 13.9 | `WARN` | — | `CANDIDATE_FOR_HUMAN_REVIEW` | `KNOWN_PLANET` |
| `eval_06` | TIC 241249530 b (`TIC 241249530`) | Tier 2: Hard Edge Case | positive | 20 | YES | 29.6 | `WARN` | — | `HOLD_NEED_DATA` | `KNOWN_PLANET` |
| `eval_07` | HD 80606 b (`TIC 457134360`) | Tier 2: Hard Edge Case | positive | 21 | YES | 54.0 | `WARN` | — | `REJECT` | `KNOWN_PLANET` |
| `eval_08` | TOI-813 b (`TIC 55525572`) | Tier 2: Hard Edge Case | positive | 5 | YES | 19.8 | `WARN` | — | `CANDIDATE_FOR_HUMAN_REVIEW` | `KNOWN_PLANET` |
| `eval_09` | HD 114082 b (`TIC 441546821`) | Tier 2: Hard Edge Case | positive | 38 | YES | 37.6 | `WARN` | — | `CANDIDATE_FOR_HUMAN_REVIEW` | `KNOWN_PLANET` |
| `eval_10` | HIP 9618 c (`TIC 306263608`) | Tier 3: Shallow Sub-Neptune | positive | 17 | YES | 22.6 | `WARN` | — | `HOLD_NEED_DATA` | `KNOWN_PLANET` |
| `eval_11` | TOI-5678 b (`TIC 209464063`) | Tier 3: Shallow Sub-Neptune | positive | 4 | YES | 12.0 | `WARN` | — | `CANDIDATE_FOR_HUMAN_REVIEW` | `KNOWN_PLANET` |
| `eval_12` | HD 22946 d (`TIC 100990000`) | Tier 3: Shallow Sub-Neptune | positive | 4 | YES | 13.9 | `WARN` | — | `HOLD_NEED_DATA` | `KNOWN_PLANET` |
| `eval_13` | TOI-2490 b (BD) (`TIC 77437543`) | Tier 4: Long-Period Impostor | negative | 32 | YES | 59.5 | `WARN` | — | `CANDIDATE_FOR_HUMAN_REVIEW` | `KNOWN_TOI` |
| `eval_14` | TIC 231005575 (LMEB) (`TIC 231005575`) | Tier 4: Long-Period Impostor | negative | 3 | YES | 79.8 | `FAIL` | gaia_epoch_rv | `REJECT` | `NOVEL` |
| `eval_15` | TOI-222 (LMEB) (`TIC 144440290`) | Tier 4: Long-Period Impostor | negative | 2 | 5σ | 5.3 | `FAIL` | rho_star_consistency, fpp_indicative | `REJECT` | `KNOWN_EB` |

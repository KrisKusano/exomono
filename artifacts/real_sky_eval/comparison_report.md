# ExoMono Real-Sky Evaluation — Run 1 (Non-LLM) vs Run 2 (Antigravity LLM)

- **Run 1 Backend:** `deterministic_skeptic` (`exomono-rule-v1`)
- **Run 2 Backend:** `Antigravity (Gemini 4 Neon Medium)` (isolated blinded `SkepticPacket` review in Antigravity)

## Summary Comparison

| Metric | Run 1 (Non-LLM) | Run 2 (Antigravity LLM) |
| :--- | ---: | ---: |
| **Positive Strict TPR (`CANDIDATE`)** | 10/12 | 4/12 |
| **Positive Survival (`CANDIDATE` + `HOLD`)** | 11/12 | 12/12 |
| **Negative Strict Rejection (`REJECT`)** | 1/2 | 1/2 |
| **Negative Specificity (Non-`CANDIDATE`)** | 1/2 | 1/2 |
| **Citation Validation Pass Rate** | 14/14 | 14/14 |

## Target-by-Target Breakdown

| ID | Target | Label | Blind 7σ | SNR | Vet Status | Run 1 (Non-LLM) | Run 2 (LLM) | LLM Cit Valid | Agreement |
| :--- | :--- | :--- | :---: | ---: | :--- | :--- | :--- | :---: | :---: |
| `eval_01` | TOI-6692 b | positive | YES | 43.6 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `HOLD_NEED_DATA` | True | **DIFF** |
| `eval_02` | TOI-4465 b | positive | YES | 83.1 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | **MATCH** |
| `eval_03` | TOI-5542 b | positive | YES | 55.7 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `HOLD_NEED_DATA` | True | **DIFF** |
| `eval_04` | TOI-2447 b | positive | YES | 105.0 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | **MATCH** |
| `eval_05` | TOI-4633 c | positive | YES | 13.9 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `HOLD_NEED_DATA` | True | **DIFF** |
| `eval_06` | TIC 241249530 b | positive | YES | 29.6 | `WARN` | `HOLD_NEED_DATA` | `HOLD_NEED_DATA` | True | **MATCH** |
| `eval_07` | HD 80606 b | positive | YES | 54.0 | `WARN` | `REJECT` | `HOLD_NEED_DATA` | True | **DIFF** |
| `eval_08` | TOI-813 b | positive | YES | 19.8 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | **MATCH** |
| `eval_09` | HD 114082 b | positive | YES | 37.6 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | **MATCH** |
| `eval_10` | HIP 9618 c | positive | YES | 22.6 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `HOLD_NEED_DATA` | True | **DIFF** |
| `eval_11` | TOI-5678 b | positive | YES | 12.0 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `HOLD_NEED_DATA` | True | **DIFF** |
| `eval_12` | HD 22946 d | positive | YES | 13.9 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `HOLD_NEED_DATA` | True | **DIFF** |
| `eval_13` | TOI-2490 b (BD) | negative | YES | 59.5 | `WARN` | `CANDIDATE_FOR_HUMAN_REVIEW` | `CANDIDATE_FOR_HUMAN_REVIEW` | True | **MATCH** |
| `eval_14` | TIC 231005575 (LMEB) | negative | NO | — | `FAIL` | `REJECT` | `REJECT` | True | **MATCH** |
| `eval_15` | TOI-222 (LMEB) | negative | NO | — | `WARN` | `N/A` | `MISSING` | False | **DIFF** |

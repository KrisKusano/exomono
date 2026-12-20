"""Offline unit tests for `exomono.agent.benchmark`."""

from __future__ import annotations

from pathlib import Path

from absl.testing import absltest

from exomono.agent.benchmark import (
    build_benchmark_suite,
    compute_fleiss_kappa,
    run_skeptic_benchmark,
    wilson_score_interval,
    write_benchmark_report,
)


class BenchmarkTest(absltest.TestCase):
    def test_wilson_ci_and_fleiss_kappa_math(self):
        lo, hi = wilson_score_interval(25, 25)
        self.assertAlmostEqual(hi, 1.0, places=6)
        self.assertGreater(lo, 0.85)

        # Perfect multi-category agreement across 3 raters
        kappa = compute_fleiss_kappa([[3, 0, 0], [0, 3, 0], [0, 0, 3], [3, 0, 0]])
        self.assertAlmostEqual(kappa, 1.0, places=6)

    def test_fifty_plus_case_benchmark_three_runs_per_case(self):
        suite = build_benchmark_suite(use_live_exofop=False, seed=2026)
        self.assertGreaterEqual(len(suite), 50)
        n_pos = sum(1 for c in suite if c.label == "positive")
        n_neg = sum(1 for c in suite if c.label == "negative")
        self.assertGreaterEqual(n_pos, 25)
        self.assertGreaterEqual(n_neg, 25)

        report = run_skeptic_benchmark(cases=suite, n_runs_per_case=3)
        self.assertEqual(report.n_cases, len(suite))
        self.assertEqual(report.n_runs_per_case, 3)
        self.assertGreaterEqual(report.sensitivity, 0.90)
        self.assertGreaterEqual(report.positive_survival_rate, report.sensitivity)
        self.assertEqual(
            report.positive_false_rejections,
            sum(
                1
                for r in report.case_records
                if r.label == "positive" and r.majority_disposition == "REJECT"
            ),
        )
        self.assertGreaterEqual(report.specificity, 0.90)
        self.assertGreaterEqual(report.inter_run_exact_agreement, 0.90)
        self.assertAlmostEqual(report.citation_validation_pass_rate, 1.0, places=6)
        self.assertEqual(report.deterministic_fail_override_count, 0)

        tmpdir = Path(self.create_tempdir().full_path)
        json_p, md_p = write_benchmark_report(report, tmpdir)
        self.assertTrue(json_p.exists())
        self.assertTrue(md_p.exists())


if __name__ == "__main__":
    absltest.main()

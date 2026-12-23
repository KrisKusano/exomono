"""Offline unit tests for `exomono.report.templates`."""

from __future__ import annotations

from absl.testing import absltest

from exomono.report.dossier import DossierData, compute_chromaticity_predictions
from exomono.report.templates import (
    render_exofop_submission,
    render_latex_parameter_table,
    render_rnaas_note,
    render_tfop_metric_block,
)
from exomono.vet.schema import CheckResult


class TemplatesTest(absltest.TestCase):
    def _sample_dossier(self) -> DossierData:
        return DossierData(
            candidate_id="tic298663873_s20",
            tic_id=298663873,
            gaia_dr4_source_id=1412260725797761536,
            sector=20,
            discovery_mode="mode_b_blind",
            ra_deg=292.1669,
            dec_deg=53.4874,
            t0_btjd=1978.1234,
            duration_hours=24.0,
            depth_ppm=4200.0,
            snr_red=22.4,
            period_p16_days=220.0,
            period_p50_days=260.8,
            period_p84_days=315.0,
            predicted_followup_windows=[(2218.0, 2293.0)],
            chromaticity=compute_chromaticity_predictions(depth_ppm=4200.0),
            checks=[
                CheckResult(
                    name="difference_image_centroid",
                    status="PASS",
                    score=0.98,
                    metrics={"centroid_offset_sigma": 0.31},
                    explanation="On-target.",
                ),
                CheckResult(
                    name="gaia_blend_budget",
                    status="PASS",
                    score=0.95,
                    metrics={"n_capable_blends": 2, "dilution_factor": 1.004},
                    explanation="Clear.",
                ),
                CheckResult(
                    name="transit_fit_morphology",
                    status="PASS",
                    score=0.95,
                    metrics={"rp_rjup": 0.72},
                    explanation="Planetary.",
                ),
                CheckResult(
                    name="fpp_indicative",
                    status="WARN",
                    score=0.75,
                    metrics={"fpp_p50": 0.0042, "nfpp_p50": 0.0001},
                    explanation="Indicative only.",
                ),
                CheckResult(
                    name="gaia_epoch_astrometry",
                    status="PASS",
                    score=0.95,
                    metrics={"ruwe": 1.01},
                    explanation="Quiet.",
                ),
                CheckResult(
                    name="gaia_epoch_rv",
                    status="PASS",
                    score=0.95,
                    metrics={"max_companion_mass_mjup_p50": 5.2},
                    explanation="Quiet.",
                ),
            ],
            aggregate_status="WARN",
        )

    def test_render_exofop_submission_contains_required_fields(self):
        out = render_exofop_submission(self._sample_dossier())
        self.assertIn("TIC 298663873", out)
        self.assertIn("1978.12340", out)
        self.assertIn("FPP_INDICATIVE", out)
        self.assertIn("0.31 sigma", out)
        self.assertIn("2 capable neighbor(s)", out)
        self.assertIn("RV required for CONFIRMED", out)

    def test_render_rnaas_note_contains_latex_and_metrics(self):
        out = render_rnaas_note(self._sample_dossier())
        self.assertIn(r"\documentclass[modern]{aastex631}", out)
        self.assertIn(r"\begin{abstract}", out)
        self.assertIn("tic298663873\\_s20", out)
        self.assertIn("mode\\_b\\_blind", out)
        self.assertIn("TIC 298663873", out)
        self.assertIn("0.72", out)
        self.assertIn("0.0042", out)
        self.assertIn(r"\begin{table}", out)
        self.assertIn(r"\end{document}", out)

    def test_render_tfop_metric_block_and_latex_table(self):
        d = self._sample_dossier()
        tfop = render_tfop_metric_block(d)
        self.assertIn("TFOP / LEO-Vetter Metric Block", tfop)
        self.assertIn("Multi-Ap / Sky Ring", tfop)
        self.assertIn("Co-Moving Centroid", tfop)
        self.assertIn("Cross-Pipeline", tfop)
        tex = render_latex_parameter_table(d)
        self.assertIn(r"\begin{tabular}{lcc}", tex)
        self.assertIn("298663873", tex)
        self.assertIn("0.0042", tex)

    def test_zero_numeric_metrics_render_not_na(self):
        """Regression test for hygiene nit: 0.0 numeric values must render as 0.00/0.0000, not N/A."""
        d = self._sample_dossier()
        d.checks = [
            CheckResult(
                name="difference_image_centroid",
                status="PASS",
                score=1.0,
                metrics={"centroid_offset_sigma": 0.0},
                explanation="Exact center.",
            ),
            CheckResult(
                name="fpp_indicative",
                status="PASS",
                score=1.0,
                metrics={"fpp_p50": 0.0, "nfpp_p50": 0.0},
                explanation="Zero FPP.",
            ),
            CheckResult(
                name="gaia_blend_budget",
                status="PASS",
                score=1.0,
                metrics={"n_capable_blends": 0, "dilution_factor": 1.0},
                explanation="Clear.",
            ),
        ]
        exofop = render_exofop_submission(d)
        self.assertIn("0.00 sigma", exofop)
        self.assertIn("0.0000", exofop)
        tex = render_latex_parameter_table(d)
        self.assertIn("0.0000", tex)


if __name__ == "__main__":
    absltest.main()

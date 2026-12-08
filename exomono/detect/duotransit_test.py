"""Unit tests for exomono.detect.duotransit (alias filtering & eccentric-EB check)."""

from absl.testing import absltest
import numpy as np

from exomono.detect import duotransit
from exomono.detect.matched_filter import SingleTransitCandidate


def _make_cand(t0: float, depth_ppm: float, dur_hr: float, err_ppm: float = 150.0):
    return SingleTransitCandidate(
        tic_id=12345,
        sector=1,
        t0_btjd=t0,
        duration_hours=dur_hr,
        ingress_fraction=0.15,
        depth_ppm=depth_ppm,
        depth_err_ppm=err_ppm,
        snr_red=20.0,
        snr_white=25.0,
        symmetry_score=0.9,
        coverage_fraction=1.0,
        in_transit_points=20,
    )


class DuotransitTest(absltest.TestCase):

    def test_harmonic_alias_enumeration_and_quiet_sector_exclusion(self):
        # Two identical dips separated by 400 days (T1=1400, T2=1800).
        # Observed quiet sector covers BTJD 1595..1605 -> kills k=2 (P=200 d, mid=1600)
        # and k=4 (P=100 d, mid=1500, 1600, 1700), while k=1 (400 d) & k=3 (133.33 d) survive.
        c1 = _make_cand(1400.0, depth_ppm=4500.0, dur_hr=12.0)
        c2 = _make_cand(1800.0, depth_ppm=4450.0, dur_hr=12.2)
        obs_t = np.concatenate([
            np.arange(1390.0, 1410.0, 0.02),
            np.arange(1595.0, 1605.0, 0.02),  # Covers T=1600!
            np.arange(1790.0, 1810.0, 0.02),
        ])

        matches = duotransit.match_duotransits([c1, c2], obs_t, min_period_days=90.0)
        self.assertLen(matches, 1)
        m = matches[0]
        self.assertFalse(m.eccentric_eb_risk)
        allowed_k = [a.harmonic_k for a in m.allowed_aliases]
        excluded_k = [a.harmonic_k for a in m.excluded_aliases]
        self.assertIn(1, allowed_k)
        self.assertIn(3, allowed_k)
        self.assertIn(2, excluded_k)
        self.assertIn(4, excluded_k)

    def test_eccentric_eb_primary_secondary_flagged(self):
        # Primary dip 12000 ppm / 8 h vs secondary dip 4000 ppm / 14 h -> eccentric EB risk!
        c1 = _make_cand(1400.0, depth_ppm=12000.0, dur_hr=8.0, err_ppm=200.0)
        c2 = _make_cand(1550.0, depth_ppm=4000.0, dur_hr=14.0, err_ppm=200.0)
        obs_t = np.concatenate([
            np.arange(1390.0, 1410.0, 0.02),
            np.arange(1540.0, 1560.0, 0.02),
        ])

        matches = duotransit.match_duotransits([c1, c2], obs_t, min_period_days=50.0)
        self.assertLen(matches, 1)
        self.assertTrue(matches[0].eccentric_eb_risk)
        self.assertIn("depth mismatch", matches[0].eccentric_eb_reason)
        self.assertIn("duration ratio", matches[0].eccentric_eb_reason)

    def test_three_transits_does_not_falsely_exclude_true_period(self):
        """Regression test: a detected intermediate transit must not exclude P=100 d."""
        c1 = _make_cand(1400.0, depth_ppm=4500.0, dur_hr=12.0)
        c2 = _make_cand(1500.0, depth_ppm=4500.0, dur_hr=12.0)
        c3 = _make_cand(1600.0, depth_ppm=4500.0, dur_hr=12.0)
        obs_t = np.concatenate([
            np.arange(1390.0, 1410.0, 0.02),
            np.arange(1490.0, 1510.0, 0.02),
            np.arange(1590.0, 1610.0, 0.02),
        ])

        matches = duotransit.match_duotransits([c1, c2, c3], obs_t, min_period_days=50.0)
        # Find the (1400, 1600) pair and verify k=2 (P=100 d) is ALLOWED, not excluded.
        pair_13 = [m for m in matches if m.t1_btjd == 1400.0 and m.t2_btjd == 1600.0]
        self.assertLen(pair_13, 1)
        allowed_k = [a.harmonic_k for a in pair_13[0].allowed_aliases]
        self.assertIn(2, allowed_k)


if __name__ == "__main__":
    absltest.main()

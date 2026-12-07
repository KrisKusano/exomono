"""Unit tests for exomono.data.tess (quality flag bit verification & utilities)."""

from absl.testing import absltest
import numpy as np

from exomono.data import tess


class TessDataTest(absltest.TestCase):

    def test_tess_quality_flag_constants_match_spoc_spec(self):
        """Regression guard ensuring our module constants stay mapped to SPOC Table 28.

        Prevents accidental refactoring swaps between Bit 5 (Argabrightening=16)
        and Bit 6 (Reaction Wheel Desaturation / momentum dump=32).
        Source: TESS Science Data Products Description (EXP-TESS-ARC-ICD-0014).
        """
        self.assertEqual(tess.FLAG_ARGABRIGHTENING, 16)
        self.assertEqual(tess.FLAG_DESAT, 32)
        self.assertEqual(tess.FLAG_MANUAL_EXCLUDE, 128)
        self.assertEqual(tess.FLAG_STRAYLIGHT, 2048)

    def test_extract_momentum_dump_and_argabrightening_times(self):
        times = np.array([1830.0, 1830.5, 1831.0, 1831.5, 1832.0])
        quality = np.array([0, 16, 32, 16 | 32, 0])

        dumps = tess.extract_momentum_dump_times(times, quality)
        argas = tess.extract_argabrightening_times(times, quality)

        np.testing.assert_allclose(dumps, [1831.0, 1831.5])
        np.testing.assert_allclose(argas, [1830.5, 1831.5])

    def test_quality_good_mask(self):
        quality = np.array([0, tess.FLAG_DESAT, tess.FLAG_ARGABRIGHTENING, 0])
        mask = tess.quality_good_mask(quality)
        np.testing.assert_array_equal(mask, [True, False, False, True])

    def test_lightcurve_dataframe_roundtrip(self):
        lc = tess.TessLightCurveData(
            tic_id=298663873,
            sector=19,
            author="SPOC",
            cadence_sec=120.0,
            time_btjd=[1830.5, 1830.7652, 1831.0],
            flux=[1.0, 0.9955, 1.0],
            flux_err=[0.0002, 0.0002, 0.0002],
            quality=[0, 0, 32],
        )
        df = lc.to_dataframe()
        self.assertEqual(len(df), 3)
        self.assertIn("quality", df.columns)
        self.assertEqual(int(df["quality"].iloc[2]), 32)


if __name__ == "__main__":
    absltest.main()

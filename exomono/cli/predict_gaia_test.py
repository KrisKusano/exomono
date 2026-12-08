"""Unit tests for exomono.cli.predict_gaia row parsing and schema-aware ADQL."""

from absl.testing import absltest

from exomono.cli import predict_gaia
from exomono.data import gaia_dr4


class PredictGaiaCliTest(absltest.TestCase):

    def test_row_to_orbit_valid_and_unpacks_corr_vec(self):
        row = {
            "source_id": 123456,
            "ra": 277.94,
            "dec": 56.65,
            "a_thiele_innes": 0.5,
            "a_thiele_innes_error": 0.02,
            "b_thiele_innes": 0.3,
            "b_thiele_innes_error": 0.02,
            "f_thiele_innes": -0.2,
            "f_thiele_innes_error": 0.02,
            "g_thiele_innes": 0.4,
            "g_thiele_innes_error": 0.02,
            "period": 300.0,
            "period_error": 1.0,
            "eccentricity": 0.2,
            "eccentricity_error": 0.03,
            "t_periastron": 500.0,
            "t_periastron_error": 2.0,
            "corr_vec": [0.0] * 21,
            "host_mass_msun": 0.85,
            "host_radius_rsun": 0.82,
        }
        orbit = predict_gaia._row_to_orbit(row)
        self.assertIsNotNone(orbit)
        self.assertEqual(orbit.source_id, 123456)
        self.assertIsNotNone(orbit.covariance_7x7)
        self.assertAlmostEqual(orbit.host_mass_msun, 0.85)
        self.assertAlmostEqual(orbit.host_radius_rsun, 0.82)

    def test_row_to_orbit_skips_malformed_eccentricity(self):
        bad_row = {
            "source_id": 999,
            "ra": 10.0,
            "dec": 10.0,
            "a_thiele_innes": 0.5,
            "b_thiele_innes": 0.3,
            "f_thiele_innes": -0.2,
            "g_thiele_innes": 0.4,
            "period": 300.0,
            "eccentricity": 1.05,  # Invalid e >= 1
            "t_periastron": 500.0,
        }
        self.assertIsNone(predict_gaia._row_to_orbit(bad_row))

    def test_build_nss_query_respects_schema_and_orders_deterministically(self):
        schema = gaia_dr4.TableSchema(
            table_name="gaiadr4.nss_two_body_orbit",
            columns=[
                gaia_dr4.ColumnSchema(column_name="source_id"),
                gaia_dr4.ColumnSchema(column_name="corr_vec"),
            ],
        )
        adql = predict_gaia._build_nss_query(schema, 25, 50.0, 2500.0, 5.0)
        self.assertIn("o.corr_vec", adql)
        self.assertNotIn("o.c_thiele_innes", adql)
        self.assertIn("ORDER BY o.significance DESC, o.source_id ASC", adql)


if __name__ == "__main__":
    absltest.main()

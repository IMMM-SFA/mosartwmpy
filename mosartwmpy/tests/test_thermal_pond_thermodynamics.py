"""Unit tests and cross-repo parity tests for ``mosartwmpy.thermal_pond.thermodynamics``."""

from __future__ import annotations

import itertools
import unittest

import numpy as np

from mosartwmpy.thermal_pond.thermodynamics import (
    condenser_pressure_inhg_scalar,
    edinger_surface_exchange_grid,
    edinger_surface_exchange_scalar,
    evaporative_heat_fraction_scalar,
    forced_evaporation_m3s_scalar,
    rankine_condenser_dispatch_scalar,
    ryan_harleman_k_s_eff_scalar,
    wet_bulb_stull_c,
)

try:
    import torch
    from thermal.thermodynamics import EdingerSurfaceHeatExchange, RankineCondenserModel

    HAS_THERMAL = True
except ImportError:
    HAS_THERMAL = False


class ThermalPondThermodynamicsTest(unittest.TestCase):
    """Physics invariants and numerical parity with ``thermal.thermodynamics``."""

    def test_condenser_pressure_monotonic_and_zero_penalty_at_design(self):
        temps = [5.0, 15.0, 20.0, 28.0, 35.0, 39.5]
        pressures = [condenser_pressure_inhg_scalar(t) for t in temps]
        for a, b in itertools.pairwise(pressures):
            self.assertLess(a, b)

        # At or below design temp (20 C), penalty is strictly 0%
        for t in (5.0, 15.0, 20.0):
            _, eta, pen_pct, delivered, derate, _, q_rej, tripped = (
                rankine_condenser_dispatch_scalar(
                    intake_temp_c=t,
                    rated_mw=1000.0,
                    design_temp_c=20.0,
                    base_eff=0.35,
                )
            )
            self.assertEqual(tripped, 0)
            self.assertAlmostEqual(pen_pct, 0.0, places=9)
            self.assertAlmostEqual(eta, 0.35, places=9)
            self.assertAlmostEqual(delivered, 1000.0, places=9)
            self.assertAlmostEqual(derate, 0.0, places=9)
            self.assertGreater(q_rej, 1500.0)

        # Hot intake (34 C) yields realistic ~1.5-4% Rankine backpressure penalty
        _, eta_hot, pen_hot, deliv_hot, derate_hot, _, q_rej_hot, tripped_hot = (
            rankine_condenser_dispatch_scalar(
                intake_temp_c=34.0,
                rated_mw=1000.0,
                design_temp_c=20.0,
                base_eff=0.35,
            )
        )
        self.assertEqual(tripped_hot, 0)
        self.assertGreater(pen_hot, 1.5)
        self.assertLess(pen_hot, 5.0)
        self.assertLess(eta_hot, 0.35)
        self.assertAlmostEqual(deliv_hot + derate_hot, 1000.0, places=6)
        self.assertGreater(q_rej_hot, 1850.0)

    def test_clean_safety_trip_at_40c(self):
        _, eta, _, delivered, derate, q_th, q_rej, tripped = rankine_condenser_dispatch_scalar(
            intake_temp_c=40.0,
            rated_mw=1200.0,
            trip_temp_c=40.0,
        )
        self.assertEqual(tripped, 1)
        self.assertEqual(eta, 0.0)
        self.assertEqual(delivered, 0.0)
        self.assertEqual(derate, 1200.0)
        self.assertEqual(q_th, 0.0)
        self.assertEqual(q_rej, 0.0)

    def test_ngcc_steam_fraction_and_trip(self):
        # Normal hot day: only 35% bottoming cycle derates
        _, _, pen_pct, delivered, derate, _, _, tripped = rankine_condenser_dispatch_scalar(
            intake_temp_c=35.0,
            rated_mw=1000.0,
            steam_fraction=0.35,
            design_temp_c=20.0,
            base_eff=0.35,
        )
        self.assertEqual(tripped, 0)
        self.assertAlmostEqual(derate, 1000.0 * 0.35 * (pen_pct / 100.0), places=5)
        self.assertAlmostEqual(delivered, 1000.0 - derate, places=5)

        # Trip knocks out entire plant cleanly
        _, _, _, deliv_t, derate_t, _, q_rej_t, tripped_t = rankine_condenser_dispatch_scalar(
            intake_temp_c=40.5,
            rated_mw=1000.0,
            steam_fraction=0.35,
            trip_temp_c=40.0,
        )
        self.assertEqual(tripped_t, 1)
        self.assertEqual(deliv_t, 0.0)
        self.assertEqual(derate_t, 1000.0)
        self.assertEqual(q_rej_t, 0.0)

    def test_edinger_grid_and_forced_evaporation(self):
        n = 6
        air = np.array([10.0, 20.0, 25.0, 30.0, 35.0, 38.0], dtype=np.float64)
        rh = np.array([75.0, 65.0, 60.0, 55.0, 50.0, 45.0], dtype=np.float64)
        wind = np.array([2.0, 3.0, 3.5, 4.0, 2.5, 1.5], dtype=np.float64)
        sw = np.array([150.0, 220.0, 260.0, 300.0, 320.0, 340.0], dtype=np.float64)
        t_ref = np.array([12.0, 21.0, 26.0, 31.0, np.nan, 36.0], dtype=np.float64)

        twb = np.empty(n)
        td = np.empty(n)
        ks = np.empty(n)
        teq = np.empty(n)
        edinger_surface_exchange_grid(n, air, rh, wind, sw, t_ref, twb, td, ks, teq)

        self.assertTrue(np.all(np.isfinite(twb)))
        self.assertTrue(np.all(twb <= air))
        self.assertTrue(np.all(td <= twb + 0.5))
        self.assertTrue(np.all(ks >= 5.0))
        self.assertTrue(np.all(teq > td))

        # Forced evaporation for a 2000 MWth nuclear rejection is ~0.5-0.7 m3/s
        ks_eff = ryan_harleman_k_s_eff_scalar(34.0, 30.0, 30.0, 3.0, False)
        f_evap = evaporative_heat_fraction_scalar(34.0, 3.0, ks_eff)
        self.assertGreaterEqual(f_evap, 0.45)
        self.assertLessEqual(f_evap, 0.85)
        evap_m3s = forced_evaporation_m3s_scalar(2000.0, 34.0, 3.0, ks_eff, False)
        self.assertGreater(evap_m3s, 0.35)
        self.assertLess(evap_m3s, 0.85)

    @unittest.skipUnless(HAS_THERMAL, "thermal package not installed")
    def test_exact_parity_with_thermal_package(self):
        # Cross-check Edinger surface exchange
        for t_a, rh, w, sw, t_ref in [
            (15.0, 70.0, 2.5, 180.0, 16.0),
            (32.5, 58.0, 4.2, 310.0, 34.0),
            (39.0, 40.0, 1.0, 420.0, 38.0),
        ]:
            twb_n, td_n, ks_n, teq_n = edinger_surface_exchange_scalar(t_a, rh, w, sw, t_ref)
            res_t = EdingerSurfaceHeatExchange.compute(
                torch.tensor(t_a, dtype=torch.float64),
                torch.tensor(rh, dtype=torch.float64),
                torch.tensor(w, dtype=torch.float64),
                torch.tensor(sw, dtype=torch.float64),
                water_temp_ref_c=torch.tensor(t_ref, dtype=torch.float64),
            )
            self.assertAlmostEqual(twb_n, float(res_t.wet_bulb_c.item()), places=6)
            self.assertAlmostEqual(td_n, float(res_t.dew_point_c.item()), places=6)
            self.assertAlmostEqual(ks_n, float(res_t.exchange_coeff_w_m2_k.item()), places=5)
            self.assertAlmostEqual(teq_n, float(res_t.equilibrium_temp_c.item()), places=5)
            self.assertAlmostEqual(
                wet_bulb_stull_c(t_a, rh),
                float(
                    EdingerSurfaceHeatExchange.wet_bulb_stull_c(
                        torch.tensor(t_a, dtype=torch.float64),
                        torch.tensor(rh, dtype=torch.float64),
                    ).item()
                ),
                places=6,
            )

        # Cross-check Rankine condenser model across normal + trip temperatures
        rankine_t = RankineCondenserModel(
            design_temp=20.0,
            base_efficiency=0.34,
            condenser_temp_rise_c=10.0,
            terminal_temp_diff_c=3.0,
            trip_temp=40.0,
        )
        for t_in in (12.0, 20.0, 28.0, 35.0, 39.5, 40.5):
            for fixed_q in (True, False):
                p_n, eta_n, pen_n, del_n, der_n, qth_n, qrej_n, trip_n = (
                    rankine_condenser_dispatch_scalar(
                        intake_temp_c=t_in,
                        rated_mw=1845.0,
                        steam_fraction=1.0,
                        design_temp_c=20.0,
                        base_eff=0.34,
                        condenser_dt_c=10.0,
                        ttd_c=3.0,
                        trip_temp_c=40.0,
                        fixed_thermal_input=fixed_q,
                    )
                )
                d_t = rankine_t.dispatch_and_heat_rejection(
                    torch.tensor(t_in, dtype=torch.float64),
                    target_mw=1845.0,
                    fixed_thermal_input=fixed_q,
                )
                self.assertAlmostEqual(p_n, float(d_t["condenser_pressure_inhg"].item()), places=5)
                self.assertAlmostEqual(eta_n, float(d_t["efficiency"].item()), places=6)
                self.assertAlmostEqual(pen_n, float(d_t["output_penalty_pct"].item()), places=5)
                self.assertAlmostEqual(del_n, float(d_t["delivered_mw"].item()), places=3)
                self.assertAlmostEqual(der_n, float(d_t["derate_mw"].item()), places=3)
                self.assertAlmostEqual(qth_n, float(d_t["thermal_input_mwth"].item()), places=3)
                self.assertAlmostEqual(qrej_n, float(d_t["rejected_heat_mwth"].item()), places=3)
                self.assertEqual(bool(trip_n), bool(d_t["tripped"].item()))


if __name__ == "__main__":
    unittest.main()

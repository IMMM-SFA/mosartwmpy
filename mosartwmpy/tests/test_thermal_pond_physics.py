"""Unit tests for transient Ryan-Harleman cooling-pond physics and Rankine coupling."""

from __future__ import annotations

import unittest

import numpy as np

from mosartwmpy.thermal_pond.pond import (
    initialize_pond_temperatures_numba,
    solve_pond_steady_equilibrium_scalar,
    step_cooling_ponds_numba,
)


class ThermalPondPhysicsTest(unittest.TestCase):
    """Physics conservation, stability, ML override, and drought tests for cooling-pond kernels."""

    def test_cooling_pond_rc_vs_oc_heatwave_and_many_to_one_aggregation(self):
        # Two complexes on same cell 0: one closed RC pond (2000 MW), one flushed OC pond (2000 MW)
        n_active = 2
        k_cx = 2
        t_eq_rc, _ = solve_pond_steady_equilibrium_scalar(
            35.0, 32.0, 32.0, 2.5, 29.0, 3800.0, 10.0e6, 0, 0.0, 1.0, 0.01, 0
        )
        t_eq_oc, _ = solve_pond_steady_equilibrium_scalar(
            35.0, 32.0, 32.0, 2.5, 29.0, 3800.0, 10.0e6, 1, 60.0, 55.0, 0.85, 0
        )
        # Closed RC pond runs significantly hotter than flushed OC pond under identical load
        self.assertGreater(t_eq_rc, t_eq_oc + 4.0)

        land_mask = np.array([1, 1], dtype=np.int64)
        chan_len = np.array([15000.0, 15000.0])
        flow = np.array([250.0, 250.0])
        res_id = np.array([np.nan, np.nan])
        res_stor = np.zeros(n_active)
        res_min = np.zeros(n_active)
        air = np.array([36.0, 36.0])
        twb = np.array([27.0, 27.0])
        ks = np.array([32.0, 32.0])
        teq = np.array([33.0, 29.0])
        wind = np.array([2.5, 2.5])

        cell_idx = np.array([0, 0], dtype=np.int64)  # both share cell 0!
        riv_idx = np.array([0, 1], dtype=np.int64)
        area = np.array([10.0e6, 10.0e6])
        depth = np.array([3.5, 3.5])
        is_oc = np.array([0, 1], dtype=np.int8)
        has_ht = np.array([0, 0], dtype=np.int8)
        is_pt = np.array([0, 0], dtype=np.int8)
        w_des = np.array([70.0, 70.0])
        d_des = np.array([1.0, 65.0])
        flush = np.array([0.01, 0.90])
        riv_hf = np.array([0.01, 0.50])
        rated = np.array([2000.0, 2000.0])
        sfrac = np.array([1.0, 1.0])
        beff = np.array([0.34, 0.34])
        tdes = np.array([20.0, 20.0])
        ttrip = np.array([40.0, 40.0])
        qshare = np.array([1.0, 1.0])
        cfs = np.array([1.0, 1.0])
        ml_in = np.array([np.nan, np.nan])
        ml_hot = np.array([np.nan, np.nan])

        t_bulk = np.zeros(k_cx)
        t_in = np.zeros(k_cx)
        t_hot = np.zeros(k_cx)
        ks_init = np.zeros(k_cx)
        initialize_pond_temperatures_numba(
            k_cx,
            cell_idx,
            riv_idx,
            air,
            twb,
            ks,
            teq,
            wind,
            area,
            is_oc,
            has_ht,
            is_pt,
            w_des,
            d_des,
            flush,
            riv_hf,
            rated,
            sfrac,
            beff,
            qshare,
            1.27,
            t_bulk,
            t_in,
            ks_init,
        )
        self.assertGreater(t_bulk[0], t_bulk[1] + 4.0)
        self.assertGreater(ks_init[0], 30.0)

        cx_del = np.zeros(k_cx)
        cx_der = np.zeros(k_cx)
        cx_sc = np.zeros(k_cx)
        cx_qrej = np.zeros(k_cx)
        cx_evap = np.zeros(k_cx)
        cx_trip = np.zeros(k_cx, dtype=np.int8)
        cx_ks = np.zeros(k_cx)

        c_bulk = np.zeros(n_active)
        c_in = np.zeros(n_active)
        c_hot = np.zeros(n_active)
        c_rated = np.zeros(n_active)
        c_del = np.zeros(n_active)
        c_der = np.zeros(n_active)
        c_qrej = np.zeros(n_active)
        c_trip = np.zeros(n_active)
        c_evap = np.zeros(n_active)

        step_cooling_ponds_numba(
            k_cx,
            10800.0,
            1.27,
            True,
            True,
            land_mask,
            chan_len,
            flow,
            res_id,
            res_stor,
            res_min,
            air,
            twb,
            ks,
            teq,
            wind,
            cell_idx,
            riv_idx,
            area,
            depth,
            is_oc,
            has_ht,
            is_pt,
            w_des,
            d_des,
            flush,
            riv_hf,
            rated,
            sfrac,
            beff,
            tdes,
            ttrip,
            qshare,
            cfs,
            ml_in,
            ml_hot,
            t_bulk,
            t_in,
            t_hot,
            cx_del,
            cx_der,
            cx_sc,
            cx_qrej,
            cx_evap,
            cx_trip,
            cx_ks,
            c_bulk,
            c_in,
            c_hot,
            c_rated,
            c_del,
            c_der,
            c_qrej,
            c_trip,
            c_evap,
        )

        # Shared cell 0 aggregates both complexes cleanly (4000 MW total)
        self.assertAlmostEqual(c_rated[0], 4000.0)
        self.assertAlmostEqual(c_del[0] + c_der[0], 4000.0, places=5)
        self.assertAlmostEqual(c_bulk[0], 0.5 * (t_bulk[0] + t_bulk[1]), places=5)
        self.assertAlmostEqual(c_hot[0], 0.5 * (t_hot[0] + t_hot[1]), places=5)
        self.assertGreaterEqual(c_hot[0], c_in[0])
        # Closed RC pond suffers higher derating (or trips) than OC pond
        self.assertGreater(cx_der[0], cx_der[1])
        # Positive forced evaporation recorded on connected makeup water cells
        self.assertGreater(c_evap.sum(), 0.5)

    def test_ml_intake_and_hotspot_overrides_trigger_clean_40c_trip(self):
        n_active = 1
        k_cx = 1
        land_mask = np.array([1], dtype=np.int64)
        chan_len = np.array([15000.0])
        flow = np.array([150.0])
        res_id = np.array([np.nan])
        res_stor = np.zeros(n_active)
        res_min = np.zeros(n_active)
        air = np.array([34.0])
        twb = np.array([26.0])
        ks = np.array([30.0])
        teq = np.array([31.0])
        wind = np.array([2.5])

        cell_idx = np.array([0], dtype=np.int64)
        riv_idx = np.array([0], dtype=np.int64)
        area = np.array([10.0e6])
        depth = np.array([3.5])
        is_oc = np.array([0], dtype=np.int8)
        has_ht = np.array([0], dtype=np.int8)
        is_pt = np.array([0], dtype=np.int8)
        w_des = np.array([60.0])
        d_des = np.array([1.0])
        flush = np.array([0.01])
        riv_hf = np.array([0.0])
        rated = np.array([2400.0])
        sfrac = np.array([1.0])
        beff = np.array([0.33])
        tdes = np.array([20.0])
        ttrip = np.array([40.0])
        qshare = np.array([1.0])
        cfs = np.array([1.0])

        # Inject ThermalPondOperator p15=40.3 C and p95=44.2 C
        ml_in = np.array([40.3])
        ml_hot = np.array([44.2])
        t_bulk = np.array([38.0])
        t_in = np.array([36.0])
        t_hot = np.array([41.0])

        cx_del = np.zeros(k_cx)
        cx_der = np.zeros(k_cx)
        cx_sc = np.zeros(k_cx)
        cx_qrej = np.zeros(k_cx)
        cx_evap = np.zeros(k_cx)
        cx_trip = np.zeros(k_cx, dtype=np.int8)
        cx_ks = np.zeros(k_cx)

        c_bulk = np.zeros(n_active)
        c_in = np.zeros(n_active)
        c_hot = np.zeros(n_active)
        c_rated = np.zeros(n_active)
        c_del = np.zeros(n_active)
        c_der = np.zeros(n_active)
        c_qrej = np.zeros(n_active)
        c_trip = np.zeros(n_active)
        c_evap = np.zeros(n_active)

        step_cooling_ponds_numba(
            k_cx,
            10800.0,
            1.27,
            True,
            True,
            land_mask,
            chan_len,
            flow,
            res_id,
            res_stor,
            res_min,
            air,
            twb,
            ks,
            teq,
            wind,
            cell_idx,
            riv_idx,
            area,
            depth,
            is_oc,
            has_ht,
            is_pt,
            w_des,
            d_des,
            flush,
            riv_hf,
            rated,
            sfrac,
            beff,
            tdes,
            ttrip,
            qshare,
            cfs,
            ml_in,
            ml_hot,
            t_bulk,
            t_in,
            t_hot,
            cx_del,
            cx_der,
            cx_sc,
            cx_qrej,
            cx_evap,
            cx_trip,
            cx_ks,
            c_bulk,
            c_in,
            c_hot,
            c_rated,
            c_del,
            c_der,
            c_qrej,
            c_trip,
            c_evap,
        )

        self.assertEqual(int(cx_trip[0]), 1)
        self.assertAlmostEqual(c_trip[0], 2400.0)
        self.assertAlmostEqual(c_del[0], 0.0)
        self.assertAlmostEqual(c_qrej[0], 0.0)
        self.assertAlmostEqual(c_in[0], 40.3, places=5)
        self.assertAlmostEqual(c_hot[0], 44.2, places=5)


if __name__ == "__main__":
    unittest.main()

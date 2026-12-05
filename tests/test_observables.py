"""Pruebas de balance y dispersión con el integrador de producción."""

from contextlib import redirect_stdout, ExitStack
from dataclasses import replace
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from analysis import normalization, spatial_populations
from batch_analysis import load_results
from config import default_parameters
from crank_nicolson import crank_nicolson
from initial_conditions import build_gaussian_packets, build_initial_state
from potentials import barrier_lattice, lattice_intervals, rectangular_barrier
from studies import (
    run_barrier_study, run_barrier_lattice_study, run_dirac_study,
    run_barrier_height_sweep, run_barrier_width_sweep,
)
from utils import save_results
from wave_packet import wave_packet_superposition


class SpatialPopulationsTests(unittest.TestCase):
    def test_exact_balance_on_grid_between_nodes_and_point_region(self):
        x = np.array([0., 1., 3., 5.])
        rho = np.array([np.ones_like(x), 2 * x])
        for a, b in [(1., 3.), (.25, .75), (.5, 3.5), (1.25, 1.25), (0., 5.)]:
            with self.subTest(a=a, b=b):
                left, region, right = spatial_populations(x, rho, a, b)
                np.testing.assert_allclose(left, [a, a**2])
                np.testing.assert_allclose(region, [b - a, b**2 - a**2])
                np.testing.assert_allclose(right, [5 - b, 25 - b**2])
                np.testing.assert_allclose(left + region + right, np.trapezoid(rho, x))
        self.assertAlmostEqual(normalization(x, np.ones_like(x)), 5.)
        with self.assertRaises(ValueError):
            spatial_populations(x, rho, -1., 3.)

    def test_lattice_geometry_and_resolution(self):
        x = np.linspace(-2, 8, 201)
        for n in (1, 2, 4):
            with self.subTest(n=n):
                intervals = lattice_intervals(-.5, .5, n, 1.)
                self.assertEqual(len(intervals), n)
                self.assertEqual(intervals[-1][1], .5 + 2 * (n - 1))
                V = barrier_lattice(x, 1., -.5, .5, n, 1.)
                starts = np.count_nonzero(np.diff(np.r_[0, V, 0]) == 1.)
                self.assertEqual(starts, n)
                for left, right in intervals:
                    self.assertEqual(right - left, 1.)
        np.testing.assert_array_equal(
            barrier_lattice(x, 1., -.5, .5, 4, 0.),
            rectangular_barrier(x, 1., -.5, 3.5),
        )
        with self.assertWarnsRegex(RuntimeWarning, "hueco"):
            barrier_lattice(x, 1., -.5, .5, 2, .001)
        for n, gap in [(0, 1.), (1, -1.), (100, 1.)]:
            with self.subTest(n=n, gap=gap), self.assertRaises(ValueError):
                barrier_lattice(x, 1., -.5, .5, n, gap)


class ScatteringTests(unittest.TestCase):
    def run_study(self, study, params):
        stdout = StringIO()
        with ExitStack() as stack:
            for name in ("plot_space_time", "plot_reflection_transmission",
                         "plot_barrier_width_sweep", "plot_barrier_height_sweep"):
                stack.enter_context(patch(f"studies.{name}"))
            stack.enter_context(redirect_stdout(stdout))
            result = study(params)
        return result, stdout.getvalue()

    def assert_balance(self, result, initial_norm=1.):
        np.testing.assert_allclose(result["P_total"], initial_norm, atol=5e-11, rtol=0.)
        np.testing.assert_allclose(
            result["P_left"] + result["P_region"] + result["P_right"],
            result["P_total"], atol=1e-12, rtol=0.,
        )

    def test_unilateral_incidence_and_spectral_barrier_reference(self):
        params = default_parameters()
        params.grid = replace(params.grid, xmin=-75., xmax=75., tf=25., dt_target=.02)
        params.wave_packet = replace(params.wave_packet, x0=-12.)
        left, stdout = self.run_study(run_barrier_study, params)
        self.assertIn("verifique que la dispersión ha terminado", stdout)
        self.assertEqual(left["incident_side"], "left")
        self.assertEqual(left["scattering_status"], "conditional")
        self.assertEqual(left["R"], left["P_left"][-1])
        self.assertEqual(left["T"], left["P_right"][-1])
        self.assert_balance(left)

        params.wave_packet = replace(params.wave_packet, x0=12., k0=-2.)
        right, _ = self.run_study(run_barrier_study, params)
        self.assertEqual(right["incident_side"], "right")
        self.assertEqual(right["R"], right["P_right"][-1])
        self.assertEqual(right["T"], right["P_left"][-1])
        np.testing.assert_allclose(left["P_left"], right["P_right"], atol=1e-10)
        np.testing.assert_allclose(left["P_right"], right["P_left"], atol=1e-10)
        self.assert_balance(right)

        # Transmisión estacionaria ponderada por la densidad gaussiana en k.
        k = np.linspace(1e-6, 6., 12000)
        q = np.sqrt((k**2 - 2).astype(complex))
        transmission = 1 / (1 + np.abs(np.sin(q) / (q * k))**2)
        spectrum = np.sqrt(2 / np.pi) * np.exp(-2 * (k - 2)**2)
        expected = np.trapezoid(transmission * spectrum, k)
        self.assertLess(float(left["P_region"][-1]), 1e-3)
        # Comparamos el potencial continuo con el escalón muestreado a dx=.05.
        fine_error = abs(left["T"] - expected)
        self.assertLess(fine_error, .01)
        early = np.searchsorted(left["t"], 10.)
        self.assertLess(fine_error, abs(left["P_right"][early] - expected))

        params.grid = replace(params.grid, dx_target=.1)
        coarse, _ = self.run_study(run_barrier_study, params)
        self.assertLess(fine_error, abs(coarse["T"] - expected))

    def test_coherent_bilateral_incidence(self):
        params = default_parameters()
        params.grid = replace(
            params.grid, xmin=-25., xmax=25., tf=4., dx_target=.1, dt_target=.02,
        )
        params.wave_packet = replace(params.wave_packet, n_packets=2, x0_positions=(-7., 7.))
        result, stdout = self.run_study(run_barrier_study, params)
        self.assertIn("incidencia desde ambos lados", stdout)
        self.assertEqual(result["scattering_status"], "spatial_only")
        self.assertIsNone(result["R"])
        self.assertIsNone(result["T_t"])
        self.assert_balance(result)
        np.testing.assert_allclose(result["P_left"], result["P_right"], atol=1e-12)

        x, t, V = result["x"], result["t"], result["V"]
        packets = build_gaussian_packets((-7., 7.), 2., 1.)
        a, b = [crank_nicolson(x, t, build_initial_state((x,), [p]), V) for p in packets]
        norm_sum = np.sqrt(normalization(x, a[0] + b[0]))
        np.testing.assert_allclose(result["psi"], (a + b) / norm_sum, atol=1e-11)
        incoherent = (np.abs(a)**2 + np.abs(b)**2) / 2
        self.assertGreater(np.max(np.abs(result["probability"][-1] - incoherent[-1])), .01)

    def test_ten_barrier_reference_and_interior_packet(self):
        params = default_parameters()
        params.wave_packet = replace(
            params.wave_packet, x0=-15., n_packets=2, x0_positions=(-15., 15.),
        )
        params.lattice = replace(params.lattice, n_obstacles=10)
        result, stdout = self.run_study(run_barrier_lattice_study, params)
        self.assertIn("paquete 2 está inicialmente centrado", stdout)
        self.assertIn("99.98%", stdout)
        self.assertIsNone(result["R"])
        self.assertIsNone(result["T"])
        self.assertEqual((result["x1"], result["x2"]), (-.5, 18.5))
        self.assert_balance(result)
        np.testing.assert_allclose(
            [result[key][-1] for key in ("P_left", "P_region", "P_right")],
            [.554786192, .179355842, .265857966], atol=2e-8, rtol=0.,
        )

    def test_dirac_and_contiguous_network_use_effective_limits(self):
        params = default_parameters()
        params.grid = replace(params.grid, xmin=-20., xmax=15., tf=1., dx_target=.2)
        params.barrier = replace(params.barrier, x1=-.53)
        params.lattice = replace(params.lattice, n_obstacles=3, gap=0.)
        result, _ = self.run_study(run_barrier_lattice_study, params)
        self.assertAlmostEqual(result["x2"] - result["x1"], 3.09)
        self.assertEqual(np.max(result["V"]), 1.)
        self.assert_balance(result)

        delta, _ = self.run_study(run_dirac_study, params)
        self.assertEqual(delta["x1"], delta["x2"])
        self.assertEqual(delta["x"][np.argmax(delta["V"])], delta["x1"])
        np.testing.assert_array_equal(delta["P_region"], 0.)
        self.assert_balance(delta)
        params.barrier = replace(params.barrier, x1=15.1)
        with self.assertRaisesRegex(ValueError, "dominio espacial"):
            self.run_study(run_dirac_study, params)

    def test_away_from_potential_and_near_wall_run_with_warning(self):
        params = default_parameters()
        params.grid = replace(params.grid, xmin=-11., xmax=1., tf=.05, dx_target=.1)
        params.wave_packet = replace(params.wave_packet, x0=-6., k0=-2.)
        result, stdout = self.run_study(run_barrier_study, params)
        self.assertIn("se aleja", stdout)
        self.assertIn("una pared", stdout)
        self.assertIsNone(result["T"])
        # Dirichlet proyecta a cero la densidad inicial que había en los extremos.
        x = result["x"]
        initial = build_initial_state((x,), build_gaussian_packets((-6.,), -2., 1.))
        removed = (x[1] - x[0]) * np.sum(np.abs(initial[[0, -1]])**2) / 2
        self.assertGreater(removed, 0)
        self.assert_balance(result, initial_norm=1. - removed)

    def test_sweeps_and_compatible_output_formats(self):
        params = default_parameters()
        params.grid = replace(params.grid, xmin=-20., xmax=16., tf=.04, dx_target=.1)
        for study in (run_barrier_height_sweep, run_barrier_width_sweep):
            result, _ = self.run_study(study, params)
            self.assert_balance(result)
            np.testing.assert_array_equal(result["R"], result["P_left"])

        result, _ = self.run_study(run_barrier_study, params)
        with TemporaryDirectory() as directory:
            with patch("output_paths._RUN_DIR", Path(directory)):
                with redirect_stdout(StringIO()):
                    npz = save_results(result, params, "barrier", "data.npz")
                    csv = save_results(result, params, "barrier", "results_test.csv")
                    table = load_results(csv_paths=[csv])
            with np.load(npz) as data:
                for key in ("x", "t", "probability", "P_left", "P_right", "P_region", "P_total"):
                    np.testing.assert_array_equal(data[key], result[key])
                self.assertEqual(float(data["interaction_x2"]), .5)
            self.assertEqual(len(table), len(result["x"]) * len(result["t"]))
            self.assertEqual(table["interaction_x1"].iloc[0], -.5)
            self.assertEqual(table.columns[-4:-1].tolist(), ["t", "x", "probability"])

    def test_separate_spatial_and_temporal_convergence(self):
        def final(dx, dt):
            x = np.linspace(-20, 20, round(40 / dx) + 1)
            t = np.linspace(0, 2., round(2. / dt) + 1)
            initial = wave_packet_superposition(x, 0., (-6.,), 2., 1.)
            u = crank_nicolson(x, t, initial, np.zeros_like(x))
            np.testing.assert_allclose(normalization(x, u), 1., rtol=0., atol=1e-10)
            return x, u[-1]

        spatial_errors = []
        for dx in (.4, .2, .1):
            x, u = final(dx, .004)
            exact = wave_packet_superposition(x, 2., (-6.,), 2., 1.)
            spatial_errors.append(np.sqrt(normalization(x, u - exact)))
        self.assertLess(spatial_errors[1], spatial_errors[0] / 3)
        self.assertLess(spatial_errors[2], spatial_errors[1] / 3)

        x, reference = final(.1, .001)
        temporal_errors = [
            np.sqrt(normalization(x, final(.1, dt)[1] - reference)) for dt in (.08, .04, .02)
        ]
        self.assertLess(temporal_errors[1], temporal_errors[0] / 3)
        self.assertLess(temporal_errors[2], temporal_errors[1] / 3)


if __name__ == "__main__":
    unittest.main()

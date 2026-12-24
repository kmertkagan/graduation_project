"""Unit tests for the dimension-scaling experiment helpers."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scaling_analysis import (
    SeparableQuadraticLoss,
    measure_scaling,
    write_scaling_csv,
)


class ScalingAnalysisTests(unittest.TestCase):
    def test_separable_loss_matches_diagonal_quadratic_definition(self) -> None:
        diagonal = np.array([2.0, 4.0], dtype=np.float64)
        loss = SeparableQuadraticLoss(diagonal)

        self.assertEqual(loss.dimension, 2)
        self.assertTrue(loss.is_convex)
        self.assertEqual(loss.name, "Separable Quadratic Loss")
        np.testing.assert_allclose(loss.known_minimizer, [0.0, 0.0])
        self.assertEqual(loss.known_minimum_value, 0.0)
        self.assertAlmostEqual(loss.evaluate([1.0, 2.0]), 9.0)
        np.testing.assert_allclose(loss.gradient([1.0, 2.0]), [2.0, 8.0])
        np.testing.assert_allclose(loss.hessian([1.0, 2.0]), np.diag(diagonal))

        with self.assertRaises(ValueError):
            SeparableQuadraticLoss([])
        with self.assertRaises(ValueError):
            SeparableQuadraticLoss([1.0, 0.0])
        with self.assertRaises(ValueError):
            SeparableQuadraticLoss([[1.0, 2.0]])

    def test_measure_scaling_returns_all_runs_and_writes_csv(self) -> None:
        measurements = measure_scaling(
            sizes=[4, 8], iteration_budget=5, repeats=1
        )

        self.assertEqual(len(measurements), 6)
        self.assertEqual(
            {(item.dimension, item.algorithm) for item in measurements},
            {
                (4, "Gradient Descent"),
                (4, "Adam"),
                (4, "Newton-Raphson"),
                (8, "Gradient Descent"),
                (8, "Adam"),
                (8, "Newton-Raphson"),
            },
        )
        for item in measurements:
            self.assertGreaterEqual(item.elapsed_seconds, 0.0)
            expected_iterations = 1 if item.algorithm == "Newton-Raphson" else 5
            self.assertEqual(item.iterations, expected_iterations)

        with tempfile.TemporaryDirectory() as directory:
            csv_path = write_scaling_csv(
                measurements, Path(directory) / "nested" / "olcekleme.csv"
            )
            self.assertTrue(csv_path.exists())
            with csv_path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(len(rows), 7)
            self.assertEqual(
                rows[0],
                ["dimension", "algorithm", "iterations", "elapsed_seconds"],
            )

        with self.assertRaises(ValueError):
            measure_scaling(sizes=[], iteration_budget=5, repeats=1)
        with self.assertRaises(ValueError):
            measure_scaling(sizes=[4], iteration_budget=0, repeats=1)
        with self.assertRaises(ValueError):
            measure_scaling(sizes=[4], iteration_budget=5, repeats=1,
                            condition_number=1.0)


if __name__ == "__main__":
    unittest.main()

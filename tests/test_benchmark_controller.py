"""Unit tests for benchmark orchestration and aggregate invariants."""

from __future__ import annotations

import unittest

import numpy as np

from domain import QuadraticLoss
from use_cases import (
    AdamOptimizer,
    BenchmarkController,
    BenchmarkResult,
    GradientDescentOptimizer,
    NewtonRaphsonOptimizer,
)


def _factories():
    return [
        lambda loss: GradientDescentOptimizer(
            loss, learning_rate=0.1, max_iterations=1000
        ),
        lambda loss: AdamOptimizer(loss, learning_rate=0.05, max_iterations=1000),
        lambda loss: NewtonRaphsonOptimizer(loss, max_iterations=10),
    ]


class BenchmarkControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.loss = QuadraticLoss()
        self.start = np.array([-1.5, 1.5], dtype=np.float64)

    def test_runs_every_optimizer_from_the_same_start(self) -> None:
        controller = BenchmarkController(self.loss, _factories())
        benchmark = controller.run(self.start)

        self.assertIs(benchmark.loss_function, self.loss)
        self.assertEqual(len(benchmark.results), 3)
        self.assertEqual(
            [result.algorithm for result in benchmark.results],
            ["Gradient Descent", "Adam", "Newton-Raphson"],
        )
        for result in benchmark.results:
            np.testing.assert_allclose(result.initial_parameters, self.start)
            np.testing.assert_allclose(result.trajectory[0], self.start)
        self.assertEqual(benchmark.best_result.algorithm, "Newton-Raphson")
        np.testing.assert_allclose(benchmark.initial_parameters, self.start)
        self.assertFalse(benchmark.initial_parameters.flags.writeable)

    def test_factories_are_recreated_for_each_run(self) -> None:
        controller = BenchmarkController(
            self.loss,
            [lambda loss: AdamOptimizer(loss, learning_rate=0.05, max_iterations=1000)],
        )
        first = controller.run(self.start)
        second = controller.run(self.start)

        np.testing.assert_allclose(
            first.results[0].trajectory,
            second.results[0].trajectory,
            atol=1e-12,
        )

    def test_rejects_invalid_factories(self) -> None:
        with self.assertRaises(ValueError):
            BenchmarkController(self.loss, [])
        with self.assertRaises(TypeError):
            BenchmarkController(self.loss, ["not callable"])  # type: ignore[list-item]
        invalid_controller = BenchmarkController(
            self.loss, [lambda loss: object()]  # type: ignore[arg-type]
        )
        with self.assertRaises(TypeError):
            invalid_controller.run(self.start)
        duplicate_controller = BenchmarkController(
            self.loss,
            [
                lambda loss: GradientDescentOptimizer(loss),
                lambda loss: GradientDescentOptimizer(loss, learning_rate=0.5),
            ],
        )
        with self.assertRaises(ValueError):
            duplicate_controller.run(self.start)

    def test_rejects_invalid_starting_point(self) -> None:
        controller = BenchmarkController(self.loss, _factories())
        with self.assertRaises(ValueError):
            controller.run([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            controller.run([np.nan, 1.0])

    def test_benchmark_result_rejects_mismatched_starts(self) -> None:
        controller = BenchmarkController(
            self.loss,
            [lambda loss: NewtonRaphsonOptimizer(loss, max_iterations=10)],
        )
        first = controller.run([-1.5, 1.5])
        second = controller.run([-2.0, 2.0])

        with self.assertRaises(ValueError):
            BenchmarkResult(
                loss_function=self.loss,
                initial_parameters=first.initial_parameters,
                results=second.results,
            )

    def test_benchmark_result_rejects_empty_results(self) -> None:
        with self.assertRaises(ValueError):
            BenchmarkResult(
                loss_function=self.loss,
                initial_parameters=self.start,
                results=(),
            )


if __name__ == "__main__":
    unittest.main()

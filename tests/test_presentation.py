"""Unit tests for the Turkish console and matplotlib adapters."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from domain import QuadraticLoss
from interface_adapters import ConsoleReporter, MatplotlibVisualizer
from use_cases import (
    AdamOptimizer,
    BenchmarkController,
    GradientDescentOptimizer,
    NewtonRaphsonOptimizer,
)


class PresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.loss = QuadraticLoss()
        cls.start = np.array([-1.5, 1.5], dtype=np.float64)
        controller = BenchmarkController(
            cls.loss,
            [
                lambda loss: GradientDescentOptimizer(
                    loss, learning_rate=0.1, max_iterations=1000
                ),
                lambda loss: AdamOptimizer(
                    loss, learning_rate=0.05, max_iterations=1000
                ),
                lambda loss: NewtonRaphsonOptimizer(
                    loss, max_iterations=10
                ),
            ],
        )
        cls.benchmark = controller.run(cls.start)

    def test_console_reporter_prints_turkish_summary(self) -> None:
        output = io.StringIO()
        ConsoleReporter().print_benchmark(self.benchmark, file=output)
        text = output.getvalue()

        self.assertIn("Kuadratik Kayıp Fonksiyonu", text)
        self.assertIn("Başlangıç noktası", text)
        self.assertIn("Algoritma", text)
        self.assertIn("İterasyon", text)
        self.assertIn("Son Hata", text)
        self.assertIn("Yakınsadı", text)
        self.assertIn("Gradient Descent (GD)", text)
        self.assertIn("En düşük hataya ulaşan algoritma", text)

    def test_matplotlib_adapter_writes_both_figures(self) -> None:
        visualizer = MatplotlibVisualizer(dpi=60)

        with tempfile.TemporaryDirectory() as directory:
            output_directory = Path(directory) / "nested"
            surface = visualizer.plot_loss_surface(
                self.loss,
                output_directory / "yuzey.png",
                x_limits=(-2.5, 4.5),
                y_limits=(-2.5, 4.5),
                resolution=30,
            )
            trajectory = visualizer.plot_trajectories(
                self.benchmark,
                output_directory / "yorunge.png",
                x_limits=(-2.5, 4.5),
                y_limits=(-2.5, 4.5),
                resolution=40,
            )

            self.assertTrue(surface.exists())
            self.assertTrue(trajectory.exists())
            self.assertGreater(surface.stat().st_size, 1000)
            self.assertGreater(trajectory.stat().st_size, 1000)

    def test_matplotlib_adapter_writes_convergence_curves(self) -> None:
        visualizer = MatplotlibVisualizer(dpi=60)

        with tempfile.TemporaryDirectory() as directory:
            convergence = visualizer.plot_convergence_curves(
                self.benchmark,
                Path(directory) / "nested" / "yakinsama.png",
            )

            self.assertTrue(convergence.exists())
            self.assertGreater(convergence.stat().st_size, 1000)
            with self.assertRaises(TypeError):
                visualizer.plot_convergence_curves(
                    "not a benchmark",  # type: ignore[arg-type]
                    Path(directory) / "bad.png",
                )

    def test_visualizer_rejects_invalid_configuration(self) -> None:
        visualizer = MatplotlibVisualizer()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                visualizer.plot_loss_surface(
                    self.loss,
                    Path(directory) / "bad.png",
                    x_limits=(1.0, 1.0),
                    y_limits=(-1.0, 1.0),
                    resolution=20,
                )
            with self.assertRaises(ValueError):
                visualizer.plot_loss_surface(
                    self.loss,
                    Path(directory) / "bad.png",
                    x_limits=(-1.0, 1.0),
                    y_limits=(-1.0, 1.0),
                    resolution=5,
                )
        with self.assertRaises(ValueError):
            MatplotlibVisualizer(dpi=0)

    def test_visualizer_requires_a_two_dimensional_loss(self) -> None:
        class _OneDimensionalLoss(QuadraticLoss):
            @property
            def dimension(self) -> int:
                return 1

        visualizer = MatplotlibVisualizer()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                visualizer.plot_loss_surface(
                    _OneDimensionalLoss(matrix=[[1.0]], center=[0.0]),
                    Path(directory) / "bad.png",
                    x_limits=(-1.0, 1.0),
                    y_limits=(-1.0, 1.0),
                    resolution=20,
                )


if __name__ == "__main__":
    unittest.main()

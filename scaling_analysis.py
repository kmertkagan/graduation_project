"""Measured dimension-scaling analysis for the three optimizers.

The script compares a fixed budget of Gradient Descent and Adam iterations
with one Newton-Raphson step on separable quadratic losses of increasing
dimension ``n``. The diagonal Hessian keeps the first-order methods at O(n)
per iteration while Newton-Raphson still performs the explicit dense
O(n^3) inverse, so the crossover between iteration cost and per-step cost is
visible in measured wall-clock times.

Run from the project root:

    .\\.venv\\Scripts\\python.exe scaling_analysis.py

Outputs are written to ``outputs/olcekleme.csv`` and
``outputs/olcekleme.png``. Timings are representative for the local machine
and vary with hardware and system load; use them for trends, not absolute
benchmarks.
"""

from __future__ import annotations

import os

# A single BLAS thread keeps the measured timings reproducible and prevents
# thread scheduling noise from hiding the cubic Newton trend.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike

from domain import FloatArray, LossFunction
from use_cases import (
    AdamOptimizer,
    GradientDescentOptimizer,
    NewtonRaphsonOptimizer,
)

DEFAULT_SIZES: tuple[int, ...] = (50, 100, 200, 400, 800, 1200, 1600)
DEFAULT_ITERATION_BUDGET = 1000
DEFAULT_REPEATS = 5
DEFAULT_CONDITION_NUMBER = 100.0
_OUTPUT_DIRECTORY = Path(__file__).resolve().parent / "outputs"
_ALGORITHM_COLORS: dict[str, str] = {
    "Gradient Descent": "#d62728",
    "Adam": "#1f77b4",
    "Newton-Raphson": "#2ca02c",
}


class SeparableQuadraticLoss(LossFunction):
    """Convex quadratic ``0.5 * sum(d_i * x_i^2)`` with a diagonal Hessian.

    The diagonal is stored as a vector so ``evaluate`` and ``gradient`` are
    O(n); ``hessian`` materializes the dense matrix because Newton-Raphson
    explicitly inverts it, which is exactly the cost being measured.
    """

    def __init__(self, diagonal: ArrayLike) -> None:
        values = np.asarray(diagonal, dtype=np.float64)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("diagonal must be a non-empty one-dimensional array.")
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError("diagonal entries must be finite and positive.")
        self._diagonal = values.copy()
        self._diagonal.setflags(write=False)

    @property
    def name(self) -> str:
        return "Separable Quadratic Loss"

    @property
    def dimension(self) -> int:
        return int(self._diagonal.size)

    @property
    def is_convex(self) -> bool:
        return True

    @property
    def known_minimizer(self) -> FloatArray:
        return np.zeros(self.dimension, dtype=np.float64)

    @property
    def known_minimum_value(self) -> float:
        return 0.0

    def evaluate(self, parameters: ArrayLike) -> float:
        vector = self.validate_parameters(parameters)
        return float(0.5 * np.sum(self._diagonal * vector * vector))

    def gradient(self, parameters: ArrayLike) -> FloatArray:
        vector = self.validate_parameters(parameters)
        return self._diagonal * vector

    def hessian(self, parameters: ArrayLike) -> FloatArray:
        self.validate_parameters(parameters)
        return np.diag(self._diagonal)


@dataclass(frozen=True)
class ScalingMeasurement:
    """Median elapsed time of one algorithm at one parameter dimension."""

    dimension: int
    algorithm: str
    iterations: int
    elapsed_seconds: float


def _create_losses(
    dimension: int, condition_number: float
) -> SeparableQuadraticLoss:
    if dimension <= 0:
        raise ValueError("dimension must be positive.")
    if not np.isfinite(condition_number) or condition_number <= 1.0:
        raise ValueError("condition_number must be finite and greater than one.")
    diagonal = np.geomspace(1.0, condition_number, dimension)
    return SeparableQuadraticLoss(diagonal)


def measure_scaling(
    sizes: Sequence[int] = DEFAULT_SIZES,
    iteration_budget: int = DEFAULT_ITERATION_BUDGET,
    repeats: int = DEFAULT_REPEATS,
    condition_number: float = DEFAULT_CONDITION_NUMBER,
) -> list[ScalingMeasurement]:
    """Measure median runtimes for selected dimensions and algorithms."""
    if iteration_budget <= 0:
        raise ValueError("iteration_budget must be positive.")
    if repeats <= 0:
        raise ValueError("repeats must be positive.")
    if not sizes:
        raise ValueError("sizes must contain at least one dimension.")

    measurements: list[ScalingMeasurement] = []
    for raw_dimension in sizes:
        dimension = int(raw_dimension)
        loss = _create_losses(dimension, condition_number)
        start = np.ones(dimension, dtype=np.float64)
        configurations = (
            (
                "Gradient Descent",
                lambda: GradientDescentOptimizer(
                    loss,
                    learning_rate=1.0 / condition_number,
                    max_iterations=iteration_budget,
                    tolerance=0.0,
                ),
            ),
            (
                "Adam",
                lambda: AdamOptimizer(
                    loss,
                    learning_rate=0.01,
                    max_iterations=iteration_budget,
                    tolerance=0.0,
                ),
            ),
            (
                "Newton-Raphson",
                lambda: NewtonRaphsonOptimizer(
                    loss,
                    learning_rate=1.0,
                    max_iterations=1,
                    tolerance=0.0,
                ),
            ),
        )

        for algorithm, factory in configurations:
            durations: list[float] = []
            iterations = 0
            for _ in range(repeats):
                optimizer = factory()
                start_time = time.perf_counter()
                result = optimizer.optimize(start)
                durations.append(time.perf_counter() - start_time)
                iterations = result.iterations
            measurements.append(
                ScalingMeasurement(
                    dimension=dimension,
                    algorithm=algorithm,
                    iterations=iterations,
                    elapsed_seconds=float(statistics.median(durations)),
                )
            )
    return measurements


def write_scaling_csv(
    measurements: Sequence[ScalingMeasurement], output_path: str | Path
) -> Path:
    """Write one CSV row per dimension and algorithm."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["dimension", "algorithm", "iterations", "elapsed_seconds"]
        )
        for measurement in measurements:
            writer.writerow(
                [
                    measurement.dimension,
                    measurement.algorithm,
                    measurement.iterations,
                    f"{measurement.elapsed_seconds:.12g}",
                ]
            )
    return path


def plot_scaling_analysis(
    measurements: Sequence[ScalingMeasurement], output_path: str | Path
) -> Path:
    """Render a log-log time-versus-dimension chart for all algorithms."""
    if not measurements:
        raise ValueError("measurements must not be empty.")

    dimensions = sorted({measurement.dimension for measurement in measurements})
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(figsize=(10.0, 7.0))
    try:
        for algorithm in ("Gradient Descent", "Adam", "Newton-Raphson"):
            series = sorted(
                (
                    measurement
                    for measurement in measurements
                    if measurement.algorithm == algorithm
                ),
                key=lambda measurement: measurement.dimension,
            )
            if not series:
                continue
            axes.loglog(
                [measurement.dimension for measurement in series],
                [measurement.elapsed_seconds for measurement in series],
                marker="o",
                linewidth=2.2,
                markersize=6,
                color=_ALGORITHM_COLORS.get(algorithm, "#7f7f7f"),
                label=algorithm,
            )

        iterations = {
            measurement.algorithm: measurement.iterations
            for measurement in measurements
        }
        first_order_iterations = iterations.get(
            "Gradient Descent", DEFAULT_ITERATION_BUDGET
        )
        axes.set_title(
            "Ölçekleme Analizi: Boyut ve Süre "
            f"(GD/Adam: {first_order_iterations} iterasyon, "
            "Newton: 1 adım)",
            fontsize=14,
            pad=14,
        )
        axes.set_xlabel("Parametre Boyutu (n)")
        axes.set_ylabel("Süre (sn)")
        axes.set_xticks(dimensions)
        axes.get_xaxis().set_major_formatter(
            matplotlib.ticker.ScalarFormatter()
        )
        axes.grid(
            True,
            which="both",
            linestyle="--",
            linewidth=0.6,
            alpha=0.35,
        )
        axes.legend(loc="best", fontsize=9, framealpha=0.92)
        figure.tight_layout()
        figure.savefig(
            path,
            dpi=200,
            bbox_inches="tight",
            facecolor="white",
        )
    finally:
        plt.close(figure)

    return path


def print_scaling_table(measurements: Sequence[ScalingMeasurement]) -> None:
    """Print a compact Turkish summary table."""
    print(
        f"{'Boyut (n)':>10} | {'Algoritma':<18} | "
        f"{'İterasyon':>9} | {'Süre (sn)':>12}"
    )
    print("-" * 60)
    for measurement in measurements:
        print(
            f"{measurement.dimension:>10} | "
            f"{measurement.algorithm:<18} | "
            f"{measurement.iterations:>9} | "
            f"{measurement.elapsed_seconds:>12.6f}"
        )


def main() -> None:
    """Run the scaling experiment and write its table and figure."""
    _OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    measurements = measure_scaling()
    csv_path = write_scaling_csv(
        measurements, _OUTPUT_DIRECTORY / "olcekleme.csv"
    )
    figure_path = plot_scaling_analysis(
        measurements, _OUTPUT_DIRECTORY / "olcekleme.png"
    )
    print_scaling_table(measurements)
    print(f"\nÖlçekleme tablosu kaydedildi: {csv_path}")
    print(f"Ölçekleme grafiği kaydedildi: {figure_path}")


if __name__ == "__main__":
    main()

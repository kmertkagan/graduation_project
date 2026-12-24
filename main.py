"""Composition root: run the benchmark and produce Turkish outputs.

Run with ``python main.py`` from the project root. Figures are written to the
``outputs/`` directory and the performance tables are printed to the console.
The output directory is resolved relative to this file, so the script also
works when it is invoked from another working directory.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from domain import LossFunction, QuadraticLoss, RosenbrockLoss
from interface_adapters import ConsoleReporter, MatplotlibVisualizer
from use_cases import (
    AdamOptimizer,
    BaseOptimizer,
    BenchmarkController,
    GradientDescentOptimizer,
    NewtonRaphsonOptimizer,
)

_OPTIMIZER_TOLERANCE = 1e-8
_QUADRATIC_START = np.array([-1.5, 1.5], dtype=np.float64)
_ROSENBROCK_START = np.array([-1.5, 1.5], dtype=np.float64)
_OUTPUT_DIRECTORY = Path(__file__).resolve().parent / "outputs"


def _build_optimizer_factories(
    gradient_descent_learning_rate: float,
    gradient_descent_iterations: int,
    adam_learning_rate: float,
    adam_iterations: int,
    newton_iterations: int,
) -> list[Callable[[LossFunction], BaseOptimizer]]:
    """Create fresh optimizer instances for each benchmark run."""
    return [
        lambda loss: GradientDescentOptimizer(
            loss,
            learning_rate=gradient_descent_learning_rate,
            max_iterations=gradient_descent_iterations,
            tolerance=_OPTIMIZER_TOLERANCE,
        ),
        lambda loss: AdamOptimizer(
            loss,
            learning_rate=adam_learning_rate,
            max_iterations=adam_iterations,
            tolerance=_OPTIMIZER_TOLERANCE,
        ),
        lambda loss: NewtonRaphsonOptimizer(
            loss,
            learning_rate=1.0,
            max_iterations=newton_iterations,
            tolerance=_OPTIMIZER_TOLERANCE,
        ),
    ]


def _run_case(
    loss_function: LossFunction,
    initial_parameters: np.ndarray,
    optimizer_factories: list[Callable[[LossFunction], BaseOptimizer]],
    file_stem: str,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    z_limits: tuple[float, float] | None,
    reporter: ConsoleReporter,
    visualizer: MatplotlibVisualizer,
) -> None:
    controller = BenchmarkController(loss_function, optimizer_factories)
    benchmark = controller.run(initial_parameters)

    reporter.print_benchmark(benchmark)

    surface_path = visualizer.plot_loss_surface(
        benchmark.loss_function,
        _OUTPUT_DIRECTORY / f"{file_stem}_3d.png",
        x_limits=x_limits,
        y_limits=y_limits,
        z_limits=z_limits,
    )
    trajectory_path = visualizer.plot_trajectories(
        benchmark,
        _OUTPUT_DIRECTORY / f"{file_stem}_yorunge.png",
        x_limits=x_limits,
        y_limits=y_limits,
    )
    convergence_path = visualizer.plot_convergence_curves(
        benchmark,
        _OUTPUT_DIRECTORY / f"{file_stem}_yakinsama.png",
    )

    print(f"3B kayıp yüzeyi kaydedildi: {surface_path}")
    print(f"Yörünge grafiği kaydedildi: {trajectory_path}")
    print(f"Yakınsama eğrisi kaydedildi: {convergence_path}")


def _configure_utf8_console() -> None:
    """Make Turkish characters render correctly in modern terminals."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def main() -> None:
    """Run both benchmark scenarios and save all presentation artifacts."""
    _configure_utf8_console()
    _OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    reporter = ConsoleReporter()
    visualizer = MatplotlibVisualizer(dpi=200)

    _run_case(
        loss_function=QuadraticLoss(),
        initial_parameters=_QUADRATIC_START,
        optimizer_factories=_build_optimizer_factories(
            gradient_descent_learning_rate=0.1,
            gradient_descent_iterations=1000,
            adam_learning_rate=0.05,
            adam_iterations=1000,
            newton_iterations=100,
        ),
        file_stem="kuadratik",
        x_limits=(-2.5, 4.5),
        y_limits=(-2.5, 4.5),
        z_limits=None,
        reporter=reporter,
        visualizer=visualizer,
    )

    _run_case(
        loss_function=RosenbrockLoss(),
        initial_parameters=_ROSENBROCK_START,
        optimizer_factories=_build_optimizer_factories(
            gradient_descent_learning_rate=2e-3,
            gradient_descent_iterations=5000,
            adam_learning_rate=0.05,
            adam_iterations=5000,
            newton_iterations=100,
        ),
        file_stem="rosenbrock",
        x_limits=(-1.8, 1.8),
        y_limits=(-0.8, 2.6),
        z_limits=(0.0, 200.0),
        reporter=reporter,
        visualizer=visualizer,
    )

    print(f"\nTüm grafikler '{_OUTPUT_DIRECTORY}' dizinine kaydedildi.")


if __name__ == "__main__":
    main()

"""Matplotlib adapters for 3D loss surfaces and 2D trajectory plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from domain import FloatArray, LossFunction
from interface_adapters.labels import algorithm_label, loss_label
from use_cases.benchmark_result import BenchmarkResult

Limits = tuple[float, float]

_ALGORITHM_COLORS: dict[str, str] = {
    "Gradient Descent": "#d62728",
    "Adam": "#1f77b4",
    "Newton-Raphson": "#2ca02c",
}
_FALLBACK_COLORS = ("#9467bd", "#ff7f0e", "#8c564b", "#e377c2")
# Positive floor for the logarithmic convergence plot. Zero losses (for
# example the one-step Newton solution of the quadratic landscape) cannot be
# drawn on a log axis, while tiny positive losses such as 5e-25 stay visible.
_LOSS_FLOOR = 1e-30


class MatplotlibVisualizer:
    """Render benchmark graphics to image files.

    The adapter uses the non-interactive Agg backend so that plots can be
    generated on servers and CI runners without a display.
    """

    def __init__(self, dpi: int = 200) -> None:
        if not isinstance(dpi, (int, np.integer)) or isinstance(dpi, bool):
            raise TypeError("dpi must be an integer.")
        if dpi <= 0:
            raise ValueError("dpi must be greater than zero.")
        self._dpi = int(dpi)

    def plot_loss_surface(
        self,
        loss_function: LossFunction,
        output_path: str | Path,
        x_limits: Limits,
        y_limits: Limits,
        resolution: int = 150,
        z_limits: Limits | None = None,
    ) -> Path:
        """Create the Turkish 3D loss-surface figure."""
        x_limits = self._validate_limits(x_limits, "x_limits")
        y_limits = self._validate_limits(y_limits, "y_limits")
        resolution = self._validate_resolution(resolution)
        if z_limits is not None:
            z_limits = self._validate_limits(z_limits, "z_limits")

        grid_x, grid_y, grid_z = self._build_grid(
            loss_function, x_limits, y_limits, resolution
        )
        path = self._prepare_output_path(output_path)

        figure = plt.figure(figsize=(10.0, 7.5))
        try:
            axes = figure.add_subplot(1, 1, 1, projection="3d")
            surface = axes.plot_surface(
                grid_x,
                grid_y,
                grid_z,
                cmap="viridis",
                linewidth=0,
                antialiased=True,
                alpha=0.92,
                vmin=None if z_limits is None else z_limits[0],
                vmax=None if z_limits is None else z_limits[1],
            )

            minimizer = loss_function.known_minimizer
            if minimizer is not None:
                axes.scatter(
                    [minimizer[0]],
                    [minimizer[1]],
                    [loss_function.evaluate(minimizer)],
                    color="#ffd166",
                    edgecolor="black",
                    marker="X",
                    s=110,
                    depthshade=False,
                    label="Bilinen Minimum",
                )
                axes.legend(loc="upper right")

            if z_limits is not None:
                axes.set_zlim(*z_limits)

            axes.set_xlim(*x_limits)
            axes.set_ylim(*y_limits)
            axes.set_xlabel("x", labelpad=8)
            axes.set_ylabel("y", labelpad=8)
            axes.set_zlabel("Kayıp Değeri", labelpad=8)
            axes.set_title(
                f"{loss_label(loss_function.name)} — 3B Kayıp Yüzeyi",
                fontsize=15,
                pad=20,
            )
            axes.view_init(elev=35, azim=-60)

            colorbar = figure.colorbar(
                surface,
                ax=axes,
                shrink=0.62,
                aspect=14,
                pad=0.10,
                label="Kayıp Değeri",
            )
            if z_limits is not None:
                colorbar.set_ticks(
                    np.linspace(z_limits[0], z_limits[1], 6)
                )
            figure.tight_layout()
            figure.savefig(
                path,
                dpi=self._dpi,
                bbox_inches="tight",
                facecolor="white",
            )
        finally:
            plt.close(figure)

        return path

    def plot_trajectories(
        self,
        benchmark: BenchmarkResult,
        output_path: str | Path,
        x_limits: Limits,
        y_limits: Limits,
        resolution: int = 180,
    ) -> Path:
        """Create the Turkish 2D contour plot with optimizer trajectories."""
        x_limits = self._validate_limits(x_limits, "x_limits")
        y_limits = self._validate_limits(y_limits, "y_limits")
        resolution = self._validate_resolution(resolution)

        grid_x, grid_y, grid_z = self._build_grid(
            benchmark.loss_function, x_limits, y_limits, resolution
        )
        path = self._prepare_output_path(output_path)

        figure, axes = plt.subplots(figsize=(10.0, 8.0))
        try:
            levels = self._contour_levels(grid_z)
            filled = axes.contourf(
                grid_x,
                grid_y,
                grid_z,
                levels=levels,
                cmap="viridis",
                extend="both",
            )
            axes.contour(
                grid_x,
                grid_y,
                grid_z,
                levels=levels,
                colors="white",
                linewidths=0.18,
                alpha=0.28,
            )
            colorbar = figure.colorbar(
                filled,
                ax=axes,
                label="Kayıp Değeri",
                pad=0.02,
                ticks=self._colorbar_ticks(levels),
                format="%.0e",
            )
            colorbar.ax.tick_params(labelsize=9)

            for index, result in enumerate(benchmark.results):
                points = self._subsample(result.trajectory)
                color = self._algorithm_color(result.algorithm, index)
                axes.plot(
                    points[:, 0],
                    points[:, 1],
                    color=color,
                    linewidth=2.2,
                    alpha=0.95,
                    label=(
                        f"{algorithm_label(result.algorithm)} "
                        f"({result.iterations} adım, "
                        f"hata={result.final_loss:.2e})"
                    ),
                    zorder=4,
                )
                axes.scatter(
                    points[-1, 0],
                    points[-1, 1],
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    s=48,
                    zorder=6,
                )

            axes.scatter(
                benchmark.initial_parameters[0],
                benchmark.initial_parameters[1],
                marker="*",
                color="black",
                edgecolor="white",
                linewidth=0.8,
                s=210,
                zorder=7,
                label="Başlangıç Noktası",
            )

            minimizer = benchmark.loss_function.known_minimizer
            if minimizer is not None:
                axes.scatter(
                    minimizer[0],
                    minimizer[1],
                    marker="X",
                    color="#ffd166",
                    edgecolor="black",
                    linewidth=0.8,
                    s=110,
                    zorder=7,
                    label="Bilinen Minimum",
                )

            axes.set_xlim(*x_limits)
            axes.set_ylim(*y_limits)
            axes.set_aspect("equal", adjustable="box")
            axes.set_xlabel("x")
            axes.set_ylabel("y")
            axes.set_title(
                f"{loss_label(benchmark.loss_function.name)} — "
                "Algoritma Yörüngeleri",
                fontsize=15,
                pad=14,
            )
            axes.grid(color="white", alpha=0.18, linewidth=0.6)
            axes.legend(loc="best", fontsize=9, framealpha=0.92)
            figure.tight_layout()
            figure.savefig(
                path,
                dpi=self._dpi,
                bbox_inches="tight",
                facecolor="white",
            )
        finally:
            plt.close(figure)

        return path

    def plot_convergence_curves(
        self,
        benchmark: BenchmarkResult,
        output_path: str | Path,
    ) -> Path:
        """Create semi-log convergence curves for every optimizer run.

        Zero losses are lifted to a tiny positive floor so they remain
        visible on the logarithmic vertical axis; positive losses are never
        raised, so precisions below the floor are preserved.
        """
        if not isinstance(benchmark, BenchmarkResult):
            raise TypeError(
                "benchmark must be a use_cases.BenchmarkResult instance."
            )

        path = self._prepare_output_path(output_path)
        figure, axes = plt.subplots(figsize=(10.0, 7.0))
        try:
            for index, result in enumerate(benchmark.results):
                history = np.asarray(result.loss_history, dtype=np.float64)
                iterations = np.arange(history.shape[0], dtype=np.int64)
                plotted_loss = np.where(
                    history > 0.0, history, _LOSS_FLOOR
                )
                axes.semilogy(
                    iterations,
                    plotted_loss,
                    color=self._algorithm_color(result.algorithm, index),
                    linewidth=2.2,
                    label=(
                        f"{algorithm_label(result.algorithm)} "
                        f"({result.iterations} adım, "
                        f"son hata={result.final_loss:.2e})"
                    ),
                )

            axes.set_xlabel("İterasyon")
            axes.set_ylabel("Kayıp Değeri")
            axes.set_title(
                f"{loss_label(benchmark.loss_function.name)} - "
                "Yakınsama Eğrileri",
                fontsize=15,
                pad=14,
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
                dpi=self._dpi,
                bbox_inches="tight",
                facecolor="white",
            )
        finally:
            plt.close(figure)

        return path

    @staticmethod
    def _build_grid(
        loss_function: LossFunction,
        x_limits: Limits,
        y_limits: Limits,
        resolution: int,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        if loss_function.dimension != 2:
            raise ValueError(
                "Visualization is only available for two-dimensional losses."
            )

        x_values = np.linspace(x_limits[0], x_limits[1], resolution)
        y_values = np.linspace(y_limits[0], y_limits[1], resolution)
        grid_x, grid_y = np.meshgrid(x_values, y_values)
        grid_z = np.empty_like(grid_x)

        for row in range(resolution):
            for column in range(resolution):
                grid_z[row, column] = loss_function.evaluate(
                    (x_values[column], y_values[row])
                )

        return grid_x, grid_y, grid_z

    @staticmethod
    def _contour_levels(grid_z: FloatArray) -> FloatArray:
        positive = grid_z[grid_z > 0.0]
        lowest = float(np.min(positive)) if positive.size else 1e-9
        lowest = max(lowest, 1e-9)
        highest = max(float(np.max(grid_z)), lowest * 10.0)
        return np.geomspace(lowest, highest, 55)

    @staticmethod
    def _colorbar_ticks(levels: FloatArray) -> FloatArray:
        lowest_exponent = int(np.ceil(np.log10(levels[0])))
        highest_exponent = int(np.floor(np.log10(levels[-1])))
        if lowest_exponent > highest_exponent:
            return np.linspace(levels[0], levels[-1], 5)

        exponent_count = highest_exponent - lowest_exponent + 1
        step = max(1, int(np.ceil(exponent_count / 7)))
        return np.power(
            10.0, np.arange(lowest_exponent, highest_exponent + 1, step)
        )

    @staticmethod
    def _subsample(points: FloatArray, max_points: int = 1200) -> FloatArray:
        if len(points) <= max_points:
            return points
        indices = np.unique(
            np.linspace(0, len(points) - 1, max_points, dtype=int)
        )
        return points[indices]

    @staticmethod
    def _algorithm_color(algorithm: str, index: int) -> str:
        return _ALGORITHM_COLORS.get(
            algorithm, _FALLBACK_COLORS[index % len(_FALLBACK_COLORS)]
        )

    @staticmethod
    def _validate_limits(limits: Limits, name: str) -> Limits:
        values = tuple(float(value) for value in limits)
        if len(values) != 2:
            raise ValueError(f"{name} must contain exactly two values.")
        if not all(np.isfinite(value) for value in values):
            raise ValueError(f"{name} must contain finite values.")
        if values[0] >= values[1]:
            raise ValueError(f"{name} must be strictly increasing.")
        return (values[0], values[1])

    @staticmethod
    def _validate_resolution(resolution: int) -> int:
        if not isinstance(resolution, (int, np.integer)) or isinstance(
            resolution, bool
        ):
            raise TypeError("resolution must be an integer.")
        if resolution < 10:
            raise ValueError("resolution must be at least 10.")
        return int(resolution)

    @staticmethod
    def _prepare_output_path(output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

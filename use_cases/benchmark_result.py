"""Aggregate output of a benchmark run."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from domain import FloatArray, LossFunction
from use_cases.optimization_result import OptimizationResult


@dataclass(frozen=True)
class BenchmarkResult:
    """Results of several optimizers started from the same point.

    The constructor enforces the two fairness invariants of the benchmark:
    every run must use the same loss function and exactly the same initial
    parameter vector.
    """

    loss_function: LossFunction
    initial_parameters: FloatArray
    results: tuple[OptimizationResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.loss_function, LossFunction):
            raise TypeError(
                "loss_function must be an implementation of LossFunction."
            )
        if not self.results:
            raise ValueError("A benchmark must contain at least one result.")

        initial = np.array(
            self.initial_parameters, dtype=np.float64, copy=True
        )
        if initial.ndim != 1:
            raise ValueError("initial_parameters must be one-dimensional.")

        for result in self.results:
            if result.loss_function != self.loss_function.name:
                raise ValueError(
                    "All benchmark results must refer to the same loss function."
                )
            if not np.array_equal(result.initial_parameters, initial):
                raise ValueError(
                    "All benchmark results must start from the same parameters."
                )

        initial.setflags(write=False)
        object.__setattr__(self, "initial_parameters", initial)

    @property
    def best_result(self) -> OptimizationResult:
        """Run that observed the smallest loss value."""
        return min(self.results, key=lambda result: result.best_loss)

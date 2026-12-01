"""Benchmark controller orchestrating several optimizers on one landscape."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from numpy.typing import ArrayLike

from domain import FloatArray, LossFunction
from use_cases.base_optimizer import BaseOptimizer
from use_cases.benchmark_result import BenchmarkResult

OptimizerFactory = Callable[[LossFunction], BaseOptimizer]


class BenchmarkController:
    """Run a set of optimizers from one shared starting point.

    Optimizers are supplied as factories rather than instances so that every
    benchmark run receives a fresh object. This matters for stateful methods
    such as Adam, whose moment estimates are reset at the start of a run.
    """

    def __init__(
        self,
        loss_function: LossFunction,
        optimizer_factories: Sequence[OptimizerFactory],
    ) -> None:
        if not isinstance(loss_function, LossFunction):
            raise TypeError(
                "loss_function must be an implementation of LossFunction."
            )

        factories = tuple(optimizer_factories)
        if not factories:
            raise ValueError("At least one optimizer factory is required.")
        if not all(callable(factory) for factory in factories):
            raise TypeError("Every optimizer factory must be callable.")

        self._loss_function = loss_function
        self._optimizer_factories = factories

    @property
    def loss_function(self) -> LossFunction:
        return self._loss_function

    def run(self, initial_parameters: ArrayLike) -> BenchmarkResult:
        """Execute every optimizer from ``initial_parameters``.

        Raises
        ------
        TypeError
            If a factory does not return a :class:`BaseOptimizer`.
        ValueError
            If two factories produce optimizers with the same name.
        """
        start = self.loss_function.validate_parameters(initial_parameters).copy()

        optimizers = [
            self._create_optimizer(factory) for factory in self._optimizer_factories
        ]
        names = [optimizer.name for optimizer in optimizers]
        if len(set(names)) != len(names):
            raise ValueError(
                "Optimizer names must be unique within a benchmark."
            )

        results = tuple(optimizer.optimize(start) for optimizer in optimizers)
        return BenchmarkResult(
            loss_function=self.loss_function,
            initial_parameters=start,
            results=results,
        )

    def _create_optimizer(self, factory: OptimizerFactory) -> BaseOptimizer:
        optimizer = factory(self.loss_function)
        if not isinstance(optimizer, BaseOptimizer):
            raise TypeError(
                "Optimizer factories must return BaseOptimizer instances."
            )
        return optimizer

"""Console presenter that prints Turkish benchmark tables."""

from __future__ import annotations

import sys
from typing import TextIO

from interface_adapters.labels import (
    algorithm_label,
    loss_label,
    status_label,
)
from use_cases.benchmark_result import BenchmarkResult


class ConsoleReporter:
    """Format benchmark results for a Turkish-speaking console user."""

    _HEADERS = (
        "Algoritma",
        "İterasyon",
        "Süre (sn)",
        "Son Hata",
        "En İyi Hata",
        "Durum",
    )

    _ALIGNMENTS = ("<", ">", ">", ">", ">", "<")

    def print_benchmark(
        self,
        benchmark: BenchmarkResult,
        file: TextIO | None = None,
    ) -> None:
        """Print one benchmark summary table."""
        stream = sys.stdout if file is None else file

        title = loss_label(benchmark.loss_function.name)
        start_point = ", ".join(
            f"{value:.4f}" for value in benchmark.initial_parameters
        )

        rows = [
            (
                algorithm_label(result.algorithm),
                str(result.iterations),
                f"{result.elapsed_seconds:.4f}",
                f"{result.final_loss:.3e}",
                f"{result.best_loss:.3e}",
                status_label(result.status),
            )
            for result in benchmark.results
        ]

        widths = [
            max(len(self._HEADERS[index]), *(len(row[index]) for row in rows))
            for index in range(len(self._HEADERS))
        ]

        print(file=stream)
        print(f"=== {title} ===", file=stream)
        print(f"Başlangıç noktası: ({start_point})", file=stream)
        print(self._format_row(self._HEADERS, widths, ("<",) * 6), file=stream)
        print("-+-".join("-" * width for width in widths), file=stream)
        for row in rows:
            print(self._format_row(row, widths, self._ALIGNMENTS), file=stream)

        best = benchmark.best_result
        print(
            "En düşük hataya ulaşan algoritma: "
            f"{algorithm_label(best.algorithm)} ({best.best_loss:.3e})",
            file=stream,
        )

    @staticmethod
    def _format_row(
        cells: tuple[str, ...],
        widths: list[int],
        alignments: tuple[str, ...],
    ) -> str:
        return " | ".join(
            f"{cell:{alignment}{width}}"
            for cell, alignment, width in zip(cells, alignments, widths)
        )

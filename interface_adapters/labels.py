"""Turkish presentation labels for loss functions, algorithms and statuses."""

from __future__ import annotations

from use_cases.optimization_result import OptimizationStatus

LOSS_LABELS: dict[str, str] = {
    "Quadratic Loss": "Kuadratik Kayıp Fonksiyonu",
    "Rosenbrock Loss": "Rosenbrock Kayıp Fonksiyonu",
}

ALGORITHM_LABELS: dict[str, str] = {
    "Gradient Descent": "Gradient Descent (GD)",
    "Adam": "Adam",
    "Newton-Raphson": "Newton-Raphson",
}

STATUS_LABELS: dict[OptimizationStatus, str] = {
    OptimizationStatus.CONVERGED: "Yakınsadı",
    OptimizationStatus.MAX_ITERATIONS: "Maks. İterasyon",
    OptimizationStatus.DIVERGED: "Iraksadı",
    OptimizationStatus.FAILED: "Başarısız",
}


def loss_label(name: str) -> str:
    """Return the Turkish display name of a loss function."""
    return LOSS_LABELS.get(name, name)


def algorithm_label(name: str) -> str:
    """Return the display name of an optimizer."""
    return ALGORITHM_LABELS.get(name, name)


def status_label(status: OptimizationStatus) -> str:
    """Return the Turkish explanation of an optimization status."""
    return STATUS_LABELS.get(status, status.value)

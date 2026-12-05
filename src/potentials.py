import warnings

import numpy as np


def _check_domain(x: np.ndarray, left: float, right: float) -> None:
    if x.size < 3:
        raise ValueError("La malla necesita al menos un nodo espacial interior.")
    if not x[0] <= left <= right <= x[-1]:
        raise ValueError("El potencial debe estar completamente dentro del dominio espacial.")


def dirac_position(x: np.ndarray, x0: float) -> float:
    """Ajusta la delta al nodo más cercano que usa el Hamiltoniano."""
    _check_domain(x, x0, x0)
    if not x[0] < x0 < x[-1]:
        raise ValueError("La delta de Dirac debe estar en el interior del dominio.")
    return float(x[1 + np.argmin(np.abs(x[1:-1] - x0))])


def delta_dirac(x: np.ndarray, V0: float, x0: float) -> np.ndarray:
    if not np.isfinite(V0):
        raise ValueError("La intensidad de Dirac debe ser finita.")
    position = dirac_position(x, x0)
    dx = x[1] - x[0]
    V = np.zeros_like(x, dtype=float)
    V[np.searchsorted(x, position)] = V0 / dx
    return V


def lattice_intervals(
    x1: float,
    x2: float,
    n_obstacles: int,
    gap: float,
) -> tuple[tuple[float, float], ...]:
    """Caras de la red, anclada en x1. Sin huecos hay una sola meseta."""
    width = x2 - x1
    if not np.isfinite(width) or width <= 0:
        raise ValueError("La anchura de las barreras debe ser positiva y finita.")
    if not isinstance(n_obstacles, (int, np.integer)) or n_obstacles < 1:
        raise ValueError("El número de barreras debe ser un entero positivo.")
    if not np.isfinite(gap) or gap < 0:
        raise ValueError("La separación entre barreras debe ser finita y no negativa.")
    if n_obstacles == 1:
        return ((x1, x2),)
    if gap == 0:
        return ((x1, x2 + (n_obstacles - 1) * width),)

    period = width + gap
    return tuple(
        (x1 + i * period, x2 + i * period)
        for i in range(n_obstacles)
    )


def sample_rectangles(
    x: np.ndarray,
    V0: float,
    intervals: tuple[tuple[float, float], ...],
) -> np.ndarray:
    """Muestrea rectángulos de igual altura definidos por sus caras."""
    if not np.isfinite(V0):
        raise ValueError("La altura de la barrera debe ser finita.")
    _check_domain(x, intervals[0][0], intervals[-1][1])
    interior = x[1:-1]
    active = np.zeros_like(x, dtype=bool)
    low_resolution = []
    for i, (left, right) in enumerate(intervals, 1):
        inside = (x >= left) & (x <= right)
        active |= inside
        if np.count_nonzero(inside[1:-1]) < 2:
            low_resolution.append(f"barrera {i}")
        if i < len(intervals):
            next_left = intervals[i][0]
            if np.count_nonzero((interior > right) & (interior < next_left)) < 2:
                low_resolution.append(f"hueco {i}")
    if low_resolution and V0 != 0:
        warnings.warn(
            "Menos de dos nodos interiores en: " + ", ".join(low_resolution)
            + ". Refina dx para resolver esta geometría.",
            RuntimeWarning,
            stacklevel=2,
        )
    return np.where(active, V0, 0.0)


def rectangular_barrier(
    x: np.ndarray,
    V0: float,
    x1: float,
    x2: float,
) -> np.ndarray:
    return sample_rectangles(x, V0, lattice_intervals(x1, x2, 1, 0.0))


def barrier_lattice(
    x: np.ndarray,
    V0: float,
    x1: float,
    x2: float,
    n_obstacles: int,
    gap: float,
) -> np.ndarray:
    return sample_rectangles(x, V0, lattice_intervals(x1, x2, n_obstacles, gap))

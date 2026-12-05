"""
Módulos de cálculo auxiliares para llamar al realizar los distintos
estudios. El método de Crank--Nicolson tiene su propio módulo independiente.
"""

import numpy as np


def probability_density(
    psi: np.ndarray,
) -> np.ndarray:
    """Calcula la densidad de probabilidad de una función de onda.

    Parameters
    ----------
    psi : np.ndarray
        Función de onda (puede ser compleja) con forma ``(nx,)`` o
        ``(nt, nx)``.

    Returns
    -------
    np.ndarray
        Densidad de probabilidad ``|psi|^2`` con la misma forma que ``psi``.
    """

    return np.abs(psi) ** 2


def normalization(
    x: np.ndarray,
    psi: np.ndarray,
    probability: np.ndarray | None = None,
) -> np.ndarray:
    """Calcula la norma de la función de onda por integración trapezoidal.

    Parameters
    ----------
    x : np.ndarray
        Coordenadas espaciales.
    psi : np.ndarray
        Función de onda con forma ``(nx,)`` o ``(nt, nx)``.
    probability : np.ndarray, optional
        Densidad de probabilidad ya calculada. Si es ``None`` se obtiene a
        partir de ``psi``.

    Returns
    -------
    np.ndarray
        Norma en cada instante temporal (un escalar si ``psi`` es 1D).
    """

    # Llamada a probability_density() en caso de que no se haya calculado la
    # probabilidad de la función de onda
    if probability is None:
        probability = probability_density(psi)

    # Integración trapezoidal
    return np.trapezoid(
        probability,
        x,
        axis=-1,
    )


def wavepacket_moments(
    x: np.ndarray,
    psi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula la posición media y la anchura espacial de un paquete de ondas.

    Parameters
    ----------
    x : np.ndarray
        Coordenadas espaciales.
    psi : np.ndarray
        Función de onda con forma ``(nx,)`` o ``(nt, nx)``.

    Returns
    -------
    x_mean : np.ndarray
        Posición media ``<x>`` en cada instante temporal.
    sigma_x : np.ndarray
        Desviación típica espacial ``sqrt(<(x - <x>)^2>)`` en cada instante
        temporal.
    """

    probability = probability_density(psi)

    # Cálculo de {norma, media, varianza} a través integración trapezoidal
    norm = np.trapezoid(
        probability,
        x,
        axis=-1,
    )

    x_mean = (
        np.trapezoid(
            probability * x,
            x,
            axis=-1,
        )
        / norm
    )

    variance = (
        np.trapezoid(
            probability * (x - np.expand_dims(x_mean, axis=-1)) ** 2,
            x,
            axis=-1,
        )
        / norm
    )

    sigma_x = np.sqrt(np.maximum(variance, 0.0))

    return x_mean, sigma_x


def spatial_populations(
    x: np.ndarray,
    probability: np.ndarray,
    x1: float,
    x2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integra la densidad lineal por tramos a ambos lados y entre los cortes.

    El último eje de probability es el espacial. Cada celda se reparte entre
    las tres regiones; los puntos de corte tienen medida nula. Si x1 == x2,
    la región central tiene anchura cero. No se renormaliza la densidad.
    """
    x = np.asarray(x, dtype=float)
    probability = np.asarray(probability)
    dx = np.diff(x) if x.ndim == 1 else np.array([])
    if x.size < 2 or not dx.size or not np.all(np.isfinite(x)) or np.any(dx <= 0):
        raise ValueError("La malla espacial debe ser finita y estrictamente creciente.")
    if probability.shape[-1:] != x.shape:
        raise ValueError("El último eje de probability debe coincidir con x.")
    if not x[0] <= x1 <= x2 <= x[-1]:
        raise ValueError("Los cortes de integración deben estar ordenados y dentro de la malla.")

    left = np.clip((x1 - x[:-1]) / dx, 0, 1)
    right = np.clip((x2 - x[:-1]) / dx, 0, 1)

    def integrate(lo, hi):
        # Integral exacta de la interpolación lineal en la fracción [lo, hi].
        width = dx * (hi - lo)
        midpoint = (hi + lo) / 2
        weights = np.zeros_like(x)
        weights[:-1] += width * (1 - midpoint)
        weights[1:] += width * midpoint
        return np.einsum("...i,i->...", probability, weights)

    return integrate(0, left), integrate(left, right), integrate(right, 1)


def reflection_transmission_over_time(
    x: np.ndarray,
    t: np.ndarray,
    psi: np.ndarray,
    x1: float,
    x2: float,
    probability: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve las poblaciones izquierda y derecha (interfaz histórica).

    La firma se conserva. El argumento t no interviene en la integración.
    Para interpretar las poblaciones como R y T se necesita conocer el lado
    de incidencia y verificar que las ondas salientes estén separadas.
    """

    if probability is None:
        probability = probability_density(psi)

    left, _, right = spatial_populations(x, probability, x1, x2)
    return left, right

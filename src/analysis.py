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
        axis=1,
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
        axis=1,
    )

    x_mean = (
        np.trapezoid(
            probability * x[None, :],
            x,
            axis=1,
        )
        / norm
    )

    variance = (
        np.trapezoid(
            probability * (x[None, :] - x_mean[:, None]) ** 2,
            x,
            axis=1,
        )
        / norm
    )

    sigma_x = np.sqrt(np.maximum(variance, 0.0))

    return x_mean, sigma_x


def reflection_transmission_over_time(
    x: np.ndarray,
    t: np.ndarray,
    psi: np.ndarray,
    x1: float,
    x2: float,
    probability: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula reflexión y transmisión en cada instante temporal.

    Parameters
    ----------
    x : np.ndarray
        Coordenadas espaciales.
    t : np.ndarray
        Instantes temporales asociados a la evolución. No interviene en el
        cálculo, ya que la densidad de probabilidad ya incluye ese eje.
    psi : np.ndarray
        Función de onda con forma ``(nt, nx)``.
    x1 : float
        Límite izquierdo de la región de potencial.
    x2 : float
        Límite derecho de la región de potencial.
    probability : np.ndarray, optional
        Densidad de probabilidad ya calculada. Si es ``None`` se obtiene a
        partir de ``psi``.

    Returns
    -------
    R : np.ndarray
        Coeficiente de reflexión en cada instante temporal.
    T : np.ndarray
        Coeficiente de transmisión en cada instante temporal.
    """

    if probability is None:
        probability = probability_density(psi)

    mask_left = x < x1
    mask_right = x > x2

    R_t = np.trapezoid(
        probability[:, mask_left],
        x[mask_left],
        axis=1,
    )

    T_t = np.trapezoid(
        probability[:, mask_right],
        x[mask_right],
        axis=1,
    )

    return R_t, T_t

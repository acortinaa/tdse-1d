import numpy as np


def probability_density(
    psi: np.ndarray,
) -> np.ndarray:

    return np.abs(psi) ** 2


def normalization(
    x: np.ndarray,
    psi: np.ndarray,
    probability: np.ndarray | None = None,
) -> np.ndarray:

    if probability is None:
        probability = probability_density(psi)

    return np.trapezoid(
        probability,
        x,
        axis=1,
    )


def wavepacket_moments(
    x: np.ndarray,
    psi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:

    probability = np.abs(psi) ** 2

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


def reflection_transmission(
    x: np.ndarray,
    psi: np.ndarray,
    x1: float,
    x2: float,
    probability: np.ndarray | None = None,
) -> tuple[float, float]:

    if probability is None:
        # Solo se necesita el último instante: evitamos construir |psi|^2 completo.
        probability_final = np.abs(psi[-1]) ** 2
    else:
        probability_final = probability[-1]

    mask_left = x < x1
    mask_right = x > x2

    R = np.trapezoid(
        probability_final[mask_left],
        x[mask_left],
    )

    T = np.trapezoid(
        probability_final[mask_right],
        x[mask_right],
    )

    return R, T


def reflection_transmission_over_time(
    x: np.ndarray,
    t: np.ndarray,
    psi: np.ndarray,
    x1: float,
    x2: float,
    probability: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:

    if probability is None:
        probability = probability_density(psi)

    mask_left = x < x1
    mask_right = x > x2

    R = np.trapezoid(
        probability[:, mask_left],
        x[mask_left],
        axis=1,
    )

    T = np.trapezoid(
        probability[:, mask_right],
        x[mask_right],
        axis=1,
    )

    return R, T

import numpy as np


def wave_packet(
    x: np.ndarray, t: float = 0.0, x0: float = 0.0, k0: float = 1.0, sigma: float = 1.0
) -> np.ndarray:
    prefactor = (
        1 / (2 * np.pi * sigma**2) ** (1 / 4) / np.sqrt(1 + 1j * t / (2 * sigma**2))
    )

    exponent = -((x - x0 - k0 * t) ** 2) / (
        4 * sigma**2 * (1 + 1j * t / (2 * sigma**2))
    )

    phase = 1j * (k0 * x - k0**2 * t / 2)
    x = np.linspace(exponent, phase)

    return prefactor * np.exp(exponent + phase)


def wave_packet_superposition(
    x: np.ndarray,
    t: float = 0.0,
    x0_positions: tuple[float, ...] = (-10.0,),
    k0: float = 1.0,
    sigma: float = 1.0,
) -> np.ndarray:
    """Solución analítica libre de una superposición con k0 alternos."""

    if not x0_positions:
        raise ValueError("Debes proporcionar al menos una posición inicial.")

    def _sum(time: float) -> np.ndarray:
        psi = np.zeros_like(x, dtype=complex)

        for index, x0 in enumerate(x0_positions):
            k0_i = k0 if index % 2 == 0 else -k0

            psi += wave_packet(
                x,
                time,
                x0=x0,
                k0=k0_i,
                sigma=sigma,
            ) * np.exp(-1j * k0_i * x0)

        return psi

    norm0 = np.trapezoid(
        np.abs(_sum(0.0)) ** 2,
        x,
    )

    if not np.isfinite(norm0) or norm0 <= 0:
        raise ValueError("La norma inicial debe ser positiva y finita.")

    return _sum(t) / np.sqrt(norm0)

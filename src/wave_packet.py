import numpy as np


def wave_packet(
    x: np.ndarray, t: float = 0.0, x0: float = 0.0, k0: float = 1.0, sigma: float = 1.0
) -> np.ndarray:
    """Evalúa la función de onda de un paquete gaussiano libre en ``x`` y ``t``.

    ``x0`` es el centro inicial, ``k0`` el número de onda y ``sigma`` la
    desviación estándar inicial de la densidad de probabilidad. En
    unidades con masa y constante de Planck reducida iguales a uno,
    el centro se desplaza a velocidad ``k0``.
    """
    # Ajusta la amplitud al dispersarse el paquete y conserva la norma en toda la recta.
    prefactor = (
        1 / (2 * np.pi * sigma**2) ** (1 / 4) / np.sqrt(1 + 1j * t / (2 * sigma**2))
    )

    # La envolvente se centra en x0 + k0 * t y se ensancha con el tiempo.
    exponent = -((x - x0 - k0 * t) ** 2) / (
        4 * sigma**2 * (1 + 1j * t / (2 * sigma**2))
    )

    # La fase de onda plana incorpora el número de onda y la energía k0**2 / 2.
    phase = 1j * (k0 * x - k0**2 * t / 2)

    return prefactor * np.exp(exponent + phase)


def wave_packet_superposition(
    x: np.ndarray,
    t: float = 0.0,
    x0_positions: tuple[float, ...] = (-10.0,),
    k0: float = 1.0,
    sigma: float = 1.0,
) -> np.ndarray:
    """Evalúa en ``x`` y ``t`` la suma coherente de varios paquetes libres.

    Cada centro de ``x0_positions`` aporta un paquete de anchura inicial
    ``sigma``. Sus números de onda alternan entre ``k0`` y ``-k0`` en el
    orden indicado. La suma se normaliza sobre la malla a partir de ``t=0``.
    """

    if not x0_positions:
        raise ValueError("Debes proporcionar al menos una posición inicial.")

    def _sum(time: float) -> np.ndarray:
        psi = np.zeros_like(x, dtype=complex)
        for index, x0 in enumerate(x0_positions):
            k0_i = k0 if index % 2 == 0 else -k0
            # El factor de fase fija a cero la fase inicial en el centro de cada paquete.
            psi += wave_packet(x, time, x0=x0, k0=k0_i, sigma=sigma) * np.exp(
                -1j * k0_i * x0
            )
        return psi

    # La integral de la densidad inicial da el cuadrado de la norma.
    norm0 = np.trapezoid(np.abs(_sum(0.0)) ** 2, x)
    if not np.isfinite(norm0) or norm0 <= 0:
        raise ValueError("La norma inicial debe ser positiva y finita.")
    return _sum(t) / np.sqrt(norm0)

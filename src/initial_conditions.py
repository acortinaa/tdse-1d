from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaussianPacket:
    """Parámetros de un paquete gaussiano en cualquier dimensión."""

    center: tuple[float, ...]
    k0: tuple[float, ...]
    sigma: tuple[float, ...]
    amplitude: complex = 1.0 + 0.0j

    def __post_init__(self):
        # Todos los parámetros espaciales deben tener la misma dimensión
        if not self.center or not (len(self.center) == len(self.k0) == len(self.sigma)):
            raise ValueError("center, k0 y sigma deben tener la misma dimensión.")

        if not np.all(np.isfinite([self.center, self.k0, self.sigma])):
            raise ValueError("Las posiciones, momentos y anchuras deben ser finitos.")

        if any(s <= 0 for s in self.sigma):
            raise ValueError("Las anchuras sigma deben ser positivas.")


def integrate_grid(f, coords):
    """Integra una función sobre una malla cartesiana mediante integración numérica trapezoidal."""

    result = np.asarray(f)

    if result.shape != tuple(len(x) for x in coords):
        raise ValueError("La forma de la función no coincide con la malla.")

    # Integramos sucesivamente sobre cada dimensión
    for i in reversed(range(len(coords))):
        result = np.trapezoid(result, x=coords[i], axis=i)

    return result.item()


def normalize(psi, coords):
    """Normaliza una función de onda."""

    norm = np.real(integrate_grid(np.abs(psi) ** 2, coords))

    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("La norma debe ser positiva y finita.")

    return psi / np.sqrt(norm)


def resolve_packet_positions(
    x0: float,
    x0_positions: tuple[float, ...],
    n_packets: int,
) -> tuple[float, ...]:
    """Resuelve y valida las posiciones iniciales de los paquetes."""

    positions = x0_positions or (x0,)

    if len(positions) != n_packets:
        raise ValueError("El número de posiciones x0 debe coincidir con n_packets.")

    if n_packets > 1 and not x0_positions:
        raise ValueError("Debe indicar una posición x0 por cada paquete.")

    return positions


def build_gaussian_packets(
    x0_positions: tuple[float, ...],
    k0: float,
    sigma: float,
) -> list[GaussianPacket]:
    """Construye paquetes 1D con sentidos de propagación alternos."""

    if not x0_positions:
        raise ValueError("Debes proporcionar al menos una posición inicial.")

    return [
        GaussianPacket(
            center=(x0,),
            k0=(k0 if index % 2 == 0 else -k0,),    # propagación alterna
            sigma=(sigma,),
        )
        for index, x0 in enumerate(x0_positions)
    ]


def gaussian_packet(coords, packet):
    """Construye UN ÚNICO paquete gaussiano normalizado."""

    ndim = len(coords)

    if ndim != len(packet.center):
        raise ValueError("La dimensión del paquete no coincide con la malla.")

    # Creamos el espacio para una función de onda compleja con la forma de la malla
    psi = np.ones(tuple(len(x) for x in coords), dtype=complex)

    for i, (x, x0, k0, sigma) in enumerate(
        zip(coords, packet.center, packet.k0, packet.sigma)
    ):
        # Preparamos la coordenada para poder utilizar broadcasting
        shape = [1] * ndim
        shape[i] = len(x)
        dx = x.reshape(shape) - x0

        # Envolvente gaussiana y fase
        psi *= np.exp(-(dx**2) / (4 * sigma**2) + 1j * k0 * dx)

    return packet.amplitude * normalize(psi, coords)


def build_initial_state(coords, packets):
    """Construye y normaliza una superposición de paquetes."""

    if not packets:
        raise ValueError("Debes proporcionar al menos un paquete.")

    psi0 = sum(
        (gaussian_packet(coords, packet) for packet in packets),
        start=np.zeros(
            tuple(len(x) for x in coords),
            dtype=complex,
        ),
    )

    return normalize(psi0, coords)

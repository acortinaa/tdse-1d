"""Definición de parámetros de los distintos estudios"""

from dataclasses import dataclass
from math import ceil


@dataclass
class GridParameters:
    """Parámetros que definen el mallado espacial y temporal empleado en la ejecución de los distintos estudios"""

    tf: float = 20.0  # tiempo final
    xmin: float = -40.0  # valor mínimo de intervalo espacial
    xmax: float = 90.0  # valor máximo de intervalo espacial

    # Resolución deseada. Estos parámetros han de ser optimizados a través de la correcta convergencia espacial y temporal del método numérico empleado (en este caso, Crank--Nicolson). Véase tendencia del error L_2.
    dx_target: float = 0.05
    dt_target: float = 0.01

    @property
    def nx(self) -> int:
        """Número de puntos espaciales."""
        return ceil((self.xmax - self.xmin) / self.dx_target) + 1

    @property
    def nt(self) -> int:
        """Número de puntos temporales."""
        return ceil(self.tf / self.dt_target) + 1


@dataclass
class WavePacketParameters:
    """Parámetros relativos a la inicialización de uno o varios paquetes de onda"""

    x0: float = -10.0  # Posición inicial del paquete (valor por defecto)
    k0: float = 2.0
    sigma: float = 1.0  # Anchura del paquete
    n_packets: int = 1  # Número de paquetes
    x0_positions: tuple[float, ...] = ()  # Posiciones x0; vacío -> usar x0


@dataclass
class BarrierParameters:
    """Parámetros de una barrera de potencial rectangular simple"""

    V0: float = 1.0  # Altura de la barrera
    x1: float = -0.5  # Posición inicial de la barrera
    x2: float = 0.5  # Posición final de la barrera


@dataclass
class LatticeParameters:
    """Parámetros de una red de barreras de potencial rectangulares simples y equiespaciadas. Únicamente se definen el número de elementos de la barrera y la distancia entre ellos"""

    n_obstacles: int = 5  # Número de barreras
    gap: float = 1.0  # Tamaño del espacio entre barreras consecutivas


@dataclass
class Parameters:
    """Agrupa todos los parámetros de los distintos estudios"""

    wave_packet: WavePacketParameters
    grid: GridParameters
    barrier: BarrierParameters
    lattice: LatticeParameters


def default_parameters() -> Parameters:
    """Devuelve una configuración completa con los valores por defecto."""

    return Parameters(
        wave_packet=WavePacketParameters(),
        grid=GridParameters(),
        barrier=BarrierParameters(),
        lattice=LatticeParameters(),
    )

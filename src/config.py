"""Definición de parámetros de los distintos estudios"""

from dataclasses import dataclass, fields, replace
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


_SECTION_CLASSES = {
    "grid": GridParameters,
    "wave_packet": WavePacketParameters,
    "barrier": BarrierParameters,
    "lattice": LatticeParameters,
}

_SECTION_FIELDS = {
    section: {parameter.name for parameter in fields(parameter_class)}
    for section, parameter_class in _SECTION_CLASSES.items()
}

_ALLOWED_SUFFIXES = {".xyz", ".csv", ".txt"}


def default_parameters() -> Parameters:
    """Devuelve una configuración completa con los valores por defecto."""

    return Parameters(
        wave_packet=WavePacketParameters(),
        grid=GridParameters(),
        barrier=BarrierParameters(),
        lattice=LatticeParameters(),
    )


def _convert_value(value: str, current_value) -> object:
    """Convierte el texto leído al tipo del valor actual del campo."""

    if isinstance(current_value, bool):
        return value.lower() in {"1", "true", "yes", "si", "sí"}

    if isinstance(current_value, int):
        return int(value)

    if isinstance(current_value, float):
        return float(value)

    if isinstance(current_value, tuple):
        return tuple(float(part.strip()) for part in value.split(",") if part.strip())

    return value


def load_parameters(path: str, base: Parameters | None = None) -> Parameters:
    """Lee un archivo .xyz, .csv o .txt y aplica los parámetros indicados.

    Empieza desde base (o desde los valores por defecto) y devuelve una nueva
    configuración. Los errores de lectura o de formato se convierten en
    ValueError con el nombre del archivo y la línea afectada.
    """

    path = str(path)

    if not path.lower().endswith(tuple(_ALLOWED_SUFFIXES)):
        raise ValueError(
            "el archivo de parámetros debe tener extensión .xyz, .csv o .txt"
        )

    try:
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError as error:
        raise ValueError(f"no se puede leer el archivo de parámetros: {path}") from error

    params = base or default_parameters()
    section = None

    for line_number, line in enumerate(lines, 1):
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()

            if section not in _SECTION_CLASSES:
                raise ValueError(
                    f"{path}:{line_number}: sección desconocida '[{section}]'"
                )

            continue

        if section is None:
            raise ValueError(
                f"{path}:{line_number}: el parámetro debe estar dentro de una sección"
            )

        if "=" not in line:
            raise ValueError(f"{path}:{line_number}: se esperaba 'clave = valor'")

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if key not in _SECTION_FIELDS[section]:
            raise ValueError(
                f"{path}:{line_number}: atributo desconocido '{key}' "
                f"en la sección [{section}]"
            )

        current_value = getattr(getattr(params, section), key)

        try:
            converted_value = _convert_value(value, current_value)
        except ValueError as error:
            raise ValueError(
                f"{path}:{line_number}: valor no válido para '{key}': {value}"
            ) from error

        updated_section = replace(
            getattr(params, section),
            **{key: converted_value},
        )
        params = replace(params, **{section: updated_section})

    return params

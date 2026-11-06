"""Definición de parámetros de los distintos estudios"""

from dataclasses import dataclass, fields
from math import ceil
from pathlib import Path
import re


@dataclass
class GridParameters:
    """Parámetros que definen el mallado espacial y temporal empleado en la ejecución de los distintos estudios"""

    tf: float = 100.0  # tiempo final
    xmin: float = -100.0  # valor mínimo de intervalo espacial
    xmax: float = 100.0  # valor máximo de intervalo espacial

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

    x0: float = (
        GridParameters.xmin // 10
    ) * 9  # Posición inicial del paquete (valor por defecto)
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


_PARAMETER_CLASSES = {
    "wave_packet": WavePacketParameters,
    "grid": GridParameters,
    "barrier": BarrierParameters,
    "lattice": LatticeParameters,
}

_ALLOWED_SUFFIXES = {".xyz", ".csv", ".txt"}

_HEADER_KEYS = {"parameter", "parametro", "parámetro", "name", "nombre", "key", "clave"}
_HEADER_VALUES = {"value", "valor"}


def default_parameters() -> Parameters:
    """Devuelve una configuración completa con los valores por defecto."""

    return Parameters(
        wave_packet=WavePacketParameters(),
        grid=GridParameters(),
        barrier=BarrierParameters(),
        lattice=LatticeParameters(),
    )


def _resolve_parameter(key: str, section: str | None) -> tuple[str, str]:
    """Traduce una clave del archivo a (categoría, campo) de la dataclass."""

    key = key.strip()

    if section and "." not in key:
        key = f"{section}.{key}"

    if "." in key:
        category, field_name = key.split(".", 1)
        category = category.strip()
    else:
        category = None
        field_name = key

    for candidate, parameter_class in _PARAMETER_CLASSES.items():
        if category is not None and category != candidate:
            continue

        for parameter in fields(parameter_class):
            if parameter.name.lower() == field_name.lower():
                return candidate, parameter.name

    if category is None:
        raise ValueError(f"parámetro desconocido: '{key}'")

    raise ValueError(f"parámetro desconocido: '{category}.{field_name}'")


def _convert_value(raw_value: str, current_value) -> object:
    """Convierte el texto leído al tipo del valor actual del campo."""

    value = raw_value.strip().strip("\"'")

    if isinstance(current_value, bool):
        return value.lower() in {"1", "true", "yes", "si", "sí"}

    if isinstance(current_value, int):
        return int(value)

    if isinstance(current_value, float):
        return float(value)

    if isinstance(current_value, tuple):
        value = value.strip("()[]")
        parts = [part for part in re.split(r"[\s,;]+", value) if part]
        return tuple(float(part) for part in parts)

    return value


def _read_parameter_file(path: Path):
    """Genera (línea, sección, clave, valor) a partir del archivo de parámetros."""

    section = None

    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()

        if not line or line.startswith(("#", "//", ";")):
            continue

        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue

        if "," in line and "=" not in line and ":" not in line:
            key, value = line.split(",", 1)
        elif "=" in line:
            key, value = line.split("=", 1)
        elif ":" in line:
            key, value = line.split(":", 1)
        else:
            parts = line.split(None, 1)

            if len(parts) != 2:
                raise ValueError(
                    f"{path}:{line_number}: no se reconoce la línea '{line}'"
                )

            key, value = parts

        key = key.strip()
        yield line_number, section, key, value.strip()

        if "." in key:
            section = None


def load_parameters(path: str | Path, base: Parameters | None = None) -> Parameters:
    """Lee un archivo .xyz, .csv o .txt y sobreescribe los parámetros indicados."""

    path = Path(path)

    if not path.exists():
        raise ValueError(f"no existe el archivo de parámetros: {path}")

    if path.suffix.lower() not in _ALLOWED_SUFFIXES:
        raise ValueError(
            "el archivo de parámetros debe tener extensión .xyz, .csv o .txt"
        )

    params = base or default_parameters()
    values = {
        category: {
            parameter.name: getattr(getattr(params, category), parameter.name)
            for parameter in fields(parameter_class)
        }
        for category, parameter_class in _PARAMETER_CLASSES.items()
    }

    for line_number, section, key, raw_value in _read_parameter_file(path):
        if (
            key.lower() in _HEADER_KEYS
            and raw_value.lower() in _HEADER_VALUES
        ):
            continue

        try:
            category, field_name = _resolve_parameter(key, section)
            current_value = getattr(getattr(params, category), field_name)
            values[category][field_name] = _convert_value(raw_value, current_value)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error

    return Parameters(
        **{
            category: parameter_class(**values[category])
            for category, parameter_class in _PARAMETER_CLASSES.items()
        }
    )

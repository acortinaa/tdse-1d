from datetime import datetime
from pathlib import Path

# Directorio raíz de todas las figuras
BASE_FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"

# Directorio de la ejecución actual
_RUN_DIR: Path | None = None


def _sanitize_name(name: str) -> str:
    """Devuelve un nombre válido para usarlo como carpeta.

    Sustituye cada grupo de caracteres no alfanuméricos ASCII (salvo _, . y -)
    por un guion bajo y elimina los guiones y puntos de los extremos.
    Si no queda ningún carácter, lanza ValueError.
    """

    clean = []
    previous_invalid = False

    for char in name:
        if char.isascii() and (char.isalnum() or char in "_.-"):
            clean.append(char)
            previous_invalid = False
        elif not previous_invalid:
            clean.append("_")
            previous_invalid = True

    name = "".join(clean).strip("._-")

    if not name:
        raise ValueError("El nombre del directorio no es válido.")

    return name


def init_run_directory(
    study: str,
    run_id: str | None = None,
) -> Path:
    """Crea y activa la carpeta de salida de la ejecución actual.

    Si no se da run_id, el nombre se forma con la fecha, la hora y el estudio.
    Si se da, se sanea y se usa directamente como nombre de carpeta.
    Devuelve la ruta creada; falla si la carpeta ya existe.
    """
    global _RUN_DIR

    if run_id is None:
        timestamp = datetime.now().strftime("%d%m%Y_%H:%M_%f")
        folder_name = f"{timestamp}_{_sanitize_name(study)}"
    else:
        folder_name = _sanitize_name(run_id)

    output_dir = BASE_FIGURES_DIR / folder_name

    # No reutilizar accidentalmente una carpeta de otra ejecución.
    output_dir.mkdir(parents=True, exist_ok=False)

    _RUN_DIR = output_dir
    return _RUN_DIR


def get_run_directory() -> Path:
    """Devuelve la carpeta de salida de la ejecución activa.

    Lanza RuntimeError si aún no se ha llamado a init_run_directory().
    """
    if _RUN_DIR is None:
        raise RuntimeError(
            "No se ha inicializado el directorio de ejecución. "
            "Llama primero a init_run_directory()."
        )

    return _RUN_DIR


def output_file(filename: str | Path) -> Path:
    """Devuelve la ruta final de un archivo de salida.

    Si filename es relativo, se coloca en la carpeta de la ejecución activa.
    Si es absoluto, se respeta. Crea la carpeta contenedora si no existe.
    """

    path = Path(filename)

    if not path.is_absolute():
        path = get_run_directory() / path

    path.parent.mkdir(parents=True, exist_ok=True)

    return path

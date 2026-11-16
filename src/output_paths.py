from datetime import datetime
from pathlib import Path

# Directorio raíz de todas las figuras
BASE_FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"

# Directorio de la ejecución actual
_RUN_DIR: Path | None = None


def _sanitize_name(name: str) -> str:
    """Sustituye caracteres no admitidos por guiones bajos."""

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
    """
    Inicializa el directorio de salida de una ejecución.

    Sin run_id:
        DDMMYYYY_HH:MM_microsegundos_estudio

    Con run_id:
        Utiliza el identificador saneado como nombre de carpeta.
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
    """Devuelve el directorio de salida de la ejecución actual."""
    if _RUN_DIR is None:
        raise RuntimeError(
            "No se ha inicializado el directorio de ejecución. "
            "Llama primero a init_run_directory()."
        )

    return _RUN_DIR


def output_file(filename: str | Path) -> Path:
    """Resuelve un nombre de archivo dentro del directorio de la ejecución."""

    path = Path(filename)

    if not path.is_absolute():
        path = get_run_directory() / path

    path.parent.mkdir(parents=True, exist_ok=True)

    return path

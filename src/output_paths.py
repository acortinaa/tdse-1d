from datetime import datetime
from pathlib import Path
import re

# Directorio raíz de todas las figuras
BASE_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Directorio de la ejecución actual
_RUN_DIR: Path | None = None


def _sanitize_name(name: str) -> str:
    """
    Devuelve un nombre válido para usarlo como carpeta.

    Sustituye cada grupo de caracteres no alfanuméricos ASCII (salvo _, . y -)
    por un guion bajo y elimina los guiones y puntos de los extremos, todo ello a
    través de una expresión regular (RegEx).
    Si no queda ningún carácter, lanza ValueError.
    """

    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._-")      # expresión RegEx para limpiar caracteres no alfanuméricos ASCII
    if not name:
        raise ValueError("El nombre del directorio no es válido.")
    return name


def init_run_directory(
    study: str,
    run_id: str | None = None,
) -> Path:
    """
    Crea y activa la carpeta de salida de la ejecución actual a través de la
    variable global _RUN_DIR.

    Si no se da run_id, el nombre se forma con la fecha, la hora y el estudio.
    Si se da, se sanea y se usa directamente como nombre de carpeta.
    Devuelve la ruta creada; falla si la carpeta ya existe.
    """
    global _RUN_DIR     # variable global para futuras funciones

    # Utilizamos _sanitize_name para limpiar los nombres de run_id o study
    if run_id is None:  # caso run_id nulo
        timestamp = datetime.now().strftime("%d%m%Y_%H:%M_%f")
        folder_name = f"{timestamp}_{_sanitize_name(study)}"
    else:   # caso existente de run_id
        folder_name = _sanitize_name(run_id)

    output_dir = BASE_RESULTS_DIR / folder_name     # se guardan en la carpeta results

    # No reutilizar accidentalmente una carpeta de otra ejecución.
    output_dir.mkdir(parents=True, exist_ok=False)

    _RUN_DIR = output_dir       # path de la carpeta de salida
    return _RUN_DIR


def get_run_directory() -> Path:
    """
    Devuelve la carpeta de salida de la ejecución activa.

    Lanza RuntimeError si aún no se ha llamado a init_run_directory().
    """
    if _RUN_DIR is None:    # comprueba a través de la variable global _RUN_DIR
        raise RuntimeError(
            "No se ha inicializado el directorio de ejecución. "
            "Llama primero a init_run_directory()."
        )

    return _RUN_DIR


def output_file(filename: str | Path) -> Path:
    """
    Devuelve la ruta final de un archivo de salida.

    Si filename es relativo, se coloca en la carpeta de la ejecución activa.
    Si es absoluto, se respeta. Crea la carpeta contenedora si no existe.
    """
    path = Path(filename)
    if not path.is_absolute():  # caso de ruta relativa, no absoluta
        path = get_run_directory() / path   # se coloca en la carpeta de la ejecución activa
    path.parent.mkdir(parents=True, exist_ok=True) # garantizamos existencia de carpeta contenedora. Si no existe, se crea
    return path

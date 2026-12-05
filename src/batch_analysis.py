"""Carga, valida y compara los resultados CSV de simulaciones por lotes."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import scienceplots  # noqa: F401

    plt.style.use(["science", "ieee"])
except ImportError:
    pass


# Buscamos el directorio de ficheros donde se guardan los resultados
BASE_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

REQUIRED_COLUMNS = ["run_id", "t", "x", "probability"]

DEFAULT_INPUT_DIR = BASE_RESULTS_DIR  # directorio de figuras/resultados
DEFAULT_PATTERN = (
    "results_*.csv"  # patrón de búsqueda dentro del directorio a especificar
)
DEFAULT_OUTPUT = BASE_RESULTS_DIR / "comparacion_lote.pdf"

PARAMETER_LABELS = {
    "study": "estudio",
    "potential_type": "tipo de potencial",
    "potential_count": "nº de potenciales",
    "wave_n_packets": "nº de paquetes",
    "wave_x0_positions": "x0",
    "wave_k0": "k0",
    "wave_sigma": "sigma",
    "barrier_V0": "V0",
    "barrier_x1": "x1",
    "barrier_x2": "x2",
    "barrier_width": "anchura",
    "lattice_n_obstacles": "nº de barreras",
    "lattice_gap": "gap",
    "interaction_x1": "inicio región",
    "interaction_x2": "fin región",
    "grid_tf": "tf",
    "grid_xmin": "xmin",
    "grid_xmax": "xmax",
    "grid_nx": "nx",
    "grid_nt": "nt",
    "grid_dx": "dx",
    "grid_dt": "dt",
}


def find_result_files(
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    pattern: str = DEFAULT_PATTERN,
) -> list[Path]:
    """Devuelve los archivos que coinciden con pattern en input_dir.

    La búsqueda incluye subcarpetas y la lista se devuelve ordenada.
    Lanza FileNotFoundError si el directorio no existe o no hay archivos.
    """

    directory = Path(input_dir)

    # Verificar existencia de directorio
    if not directory.exists():
        raise FileNotFoundError(f"No existe el directorio de resultados: {directory}")

    # Seleccionamos los ficheros que coincidan con el patrón de búsqueda
    files = sorted(directory.rglob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No se encontraron CSV con el patrón {pattern!r} en {directory}"
        )

    return files


def load_results(
    csv_paths: list[str | Path] | None = None,
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    pattern: str = DEFAULT_PATTERN,
) -> pd.DataFrame:
    """Carga los CSV indicados y devuelve un único DataFrame.

    Si no se dan rutas, busca los CSV con find_result_files. Comprueba que
    existan las columnas obligatorias y añade 'source_file' con el nombre
    del archivo de origen.
    """

    if csv_paths is None:
        csv_paths = find_result_files(input_dir=input_dir, pattern=pattern)

    frames = []

    # Aplicamos Path de forma iterativa sobre los csv_paths gracias a la función map. Luego iteramos sobre cada elemento de map -> path.
    for path in map(Path, csv_paths):
        df = pd.read_csv(path)

        missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]

        if missing:
            raise ValueError(f"{path} no contiene las columnas necesarias: {missing}")

        df = df.copy()
        df["source_file"] = path.name

        # Generamos frames: DataFrame que concatena cada df.
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    print(f"CSV cargados: {len(frames)}")
    print(f"Ejecuciones encontradas: {combined['run_id'].nunique()}")

    return combined


def parameter_columns(df: pd.DataFrame) -> list[str]:
    """Devuelve las columnas que contienen parámetros de la simulación."""

    # Exclusión de columnas sin parámetros
    excluded = set(REQUIRED_COLUMNS) | {"source_file"}

    return [column for column in df.columns if column not in excluded]


def parameter_values_by_run(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una fila por ejecución con los valores de sus parámetros."""

    columns = parameter_columns(df)

    if not columns:
        return pd.DataFrame(index=df["run_id"].drop_duplicates())

    return df.groupby("run_id", sort=False)[columns].first()


def changing_parameters(df: pd.DataFrame) -> list[str]:
    """Identifica los parámetros cuyo valor cambia entre ejecuciones."""

    per_run = parameter_values_by_run(df)

    return [
        column
        for column in per_run.columns
        if per_run[column].nunique(dropna=False) > 1
    ]


def summarize_parameters(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Imprime qué parámetros cambian y qué valor tienen en cada ejecución."""

    per_run = parameter_values_by_run(df)
    changing = changing_parameters(df)

    print("\nValores de los parámetros que cambian entre simulaciones:")

    if changing:
        print(per_run[changing].to_string())
    else:
        print("  Ninguno: todas las ejecuciones comparten configuración.")

    constant = [column for column in per_run.columns if column not in changing]

    if constant:
        print("\nParámetros constantes:")
        print(per_run[constant].iloc[0].to_string())

    return per_run, changing


def plot_comparison(
    df: pd.DataFrame,
    nrows: int | None = None,
    ncols: int | None = None,
    output: str | Path = DEFAULT_OUTPUT,
    cmap: str = "magma",
) -> Path:
    """Guarda en output la comparativa de todas las ejecuciones.

    Representa la evolución espacio-temporal de cada ejecución con curvas de
    nivel, crea la carpeta contenedora si hace falta y devuelve la ruta guardada.
    """

    run_ids = df["run_id"].drop_duplicates().tolist()

    if not run_ids:
        raise ValueError("No hay ejecuciones que representar.")

    n_runs = len(run_ids)

    # Definimos automáticamente las dimensiones de la cuadrícula.
    if nrows is None and ncols is None:
        ncols = min(3, n_runs)
        nrows = int(np.ceil(n_runs / ncols))

    elif nrows is None:
        nrows = int(np.ceil(n_runs / ncols))

    elif ncols is None:
        ncols = int(np.ceil(n_runs / nrows))

    if nrows < 1 or ncols < 1:
        raise ValueError("El número de filas y columnas debe ser positivo.")

    if nrows * ncols < n_runs:
        raise ValueError(
            f"La cuadrícula {nrows}x{ncols} no admite {n_runs} simulaciones."
        )

    # Parámetros de cada ejecución y parámetros variables.
    per_run = parameter_values_by_run(df)
    changing = changing_parameters(df)

    # Escala común para todas las simulaciones.
    vmax = df["probability"].max()

    if pd.isna(vmax) or vmax <= 0:
        vmax = 1.0

    levels = np.linspace(0.0, vmax, 31)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.5 * ncols, 3.5 * nrows),
        squeeze=False,
        layout="constrained",
    )

    contours = []

    for index, run_id in enumerate(run_ids):
        ax = axes.flat[index]

        # Seleccionamos los datos de la ejecución.
        run_df = df[df["run_id"] == run_id]

        probability = run_df.pivot_table(
            index="t",
            columns="x",
            values="probability",
            aggfunc="mean",
        )

        x = probability.columns.to_numpy(dtype=float)
        t = probability.index.to_numpy(dtype=float)
        values = probability.to_numpy(dtype=float)

        # Representación mediante curvas de nivel.
        contour = ax.contour(
            x,
            t,
            values,
            levels=levels,
            cmap=cmap,
            extend="max",
        )

        # Líneas de nivel superpuestas.
        ax.contour(
            x,
            t,
            values,
            levels=levels[1::3],
            colors="black",
            linewidths=0.35,
            alpha=0.4,
        )

        contours.append(contour)

        # Título con los parámetros que cambian, en dos columnas con separación fija.
        labels = [
            f"{PARAMETER_LABELS.get(column, column)} = {per_run.loc[run_id, column]}"
            for column in changing
        ]
        if labels:
            mid = (len(labels) + 1) // 2
            left = labels[:mid]
            right = labels[mid:]
            nlines = max(len(left), len(right))
            ax.set_title("\n" * max(nlines - 1, 0), fontsize=5.5, pad=2)
            ax.text(
                0.0, 1.02, "\n".join(left),
                transform=ax.transAxes, va="bottom", ha="left",
                fontsize=5.5, clip_on=False,
            )
            ax.text(
                0.58, 1.02, "\n".join(right),
                transform=ax.transAxes, va="bottom", ha="left",
                fontsize=5.5, clip_on=False,
            )
        else:
            ax.set_title(str(run_id), fontsize=6, pad=2)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$t$")

    # Ocultamos los subplots que no se utilizan.
    for ax in axes.flat[n_runs:]:
        ax.set_visible(False)

    # Una única barra de color compartida.
    fig.colorbar(
        contours[0],
        ax=axes.ravel().tolist(),
        label=r"$|\psi(x,t)|^2$",
    )

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\nFigura comparativa guardada en {output}")

    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Carga y compara los CSV de simulaciones por lotes.",
    )

    parser.add_argument(
        "csv",
        nargs="*",
        type=Path,
        help="CSV concretos a analizar. Si se omite, se buscan automáticamente.",
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directorio donde buscar los CSV (por defecto: {DEFAULT_INPUT_DIR}).",
    )

    parser.add_argument(
        "--pattern",
        default=DEFAULT_PATTERN,
        help=f"Patrón de búsqueda de CSV (por defecto: {DEFAULT_PATTERN}).",
    )

    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Número de filas de la cuadrícula.",
    )

    parser.add_argument(
        "--cols",
        type=int,
        default=None,
        help="Número de columnas de la cuadrícula.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Archivo de la figura comparativa (por defecto: {DEFAULT_OUTPUT}).",
    )

    parser.add_argument(
        "--cmap",
        default="magma",
        help="Mapa de colores de matplotlib.",
    )

    args = parser.parse_args()

    df = load_results(
        csv_paths=args.csv or None,
        input_dir=args.input_dir,
        pattern=args.pattern,
    )

    summarize_parameters(df)

    plot_comparison(
        df,
        nrows=args.rows,
        ncols=args.cols,
        output=args.output,
        cmap=args.cmap,
    )


if __name__ == "__main__":
    main()

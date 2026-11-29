from dataclasses import fields
import gzip

import numpy as np
import pandas as pd

from output_paths import get_run_directory, output_file


def print_parameters(
    params,
    study_name: str,
) -> None:

    data = []

    for category in fields(params):
        category_name = category.name
        category_params = getattr(params, category_name)

        for parameter in fields(category_params):
            parameter_name = parameter.name
            value = getattr(
                category_params,
                parameter_name,
            )

            data.append(
                (
                    category_name,
                    parameter_name,
                    value,
                )
            )

    df = pd.DataFrame(
        data,
        columns=["Categoría", "Parámetro", "Valor"],
    )

    print(f"\n{'=' * 50}")
    print(study_name)
    print(f"{'=' * 50}")
    print(df.to_string(index=False))
    print(f"{'=' * 50}\n")


def _flatten_parameters(
    params,
    study: str,
    run_id: str,
) -> dict:
    """Devuelve los parámetros de la ejecución como columnas planas.

    El diccionario resultante se guarda como metadatos junto a los datos.
    """

    grid = params.grid
    wave_packet = params.wave_packet
    barrier = params.barrier
    lattice = params.lattice

    potential_types = {
        "free": "none",
        "barrier": "rectangular",
        "lattice": "lattice",
        "dirac": "dirac",
    }

    if study == "lattice":
        potential_count = lattice.n_obstacles
    elif study in {"barrier", "dirac"}:
        potential_count = 1
    else:
        potential_count = 0

    positions = wave_packet.x0_positions or (wave_packet.x0,)

    return {
        "run_id": run_id,
        "study": study,
        "potential_type": potential_types.get(study, study),
        "potential_count": potential_count,
        "grid_tf": grid.tf,
        "grid_xmin": grid.xmin,
        "grid_xmax": grid.xmax,
        "grid_nx": grid.nx,
        "grid_nt": grid.nt,
        "grid_dx": (grid.xmax - grid.xmin) / (grid.nx - 1),
        "grid_dt": grid.tf / (grid.nt - 1),
        "wave_n_packets": wave_packet.n_packets,
        "wave_x0_positions": " ".join(f"{position:g}" for position in positions),
        "wave_k0": wave_packet.k0,
        "wave_sigma": wave_packet.sigma,
        "barrier_V0": barrier.V0,
        "barrier_x1": barrier.x1,
        "barrier_x2": barrier.x2,
        "barrier_width": barrier.x2 - barrier.x1,
        "lattice_n_obstacles": lattice.n_obstacles,
        "lattice_gap": lattice.gap,
    }


_SAVE_FORMATS = {
    ".csv": "csv",
    ".csv.gz": "csv.gz",
    ".npz": "npz",
    ".txt": "text",
    ".dat": "text",
    ".xyz": "text",
}


def _save_kind(filename: str) -> str:
    """Devuelve el formato de guardado según la extensión de filename.

    Los formatos posibles son 'csv', 'csv.gz', 'npz' y 'text'.
    Si la extensión no es compatible, lanza ValueError.
    """

    lowered = str(filename).lower()

    for suffix in sorted(_SAVE_FORMATS, key=len, reverse=True):
        if lowered.endswith(suffix):
            return _SAVE_FORMATS[suffix]    # selección de la extensión deseada

    # lista de valores permitidos:
    allowed = ", ".join(sorted(_SAVE_FORMATS))
    raise ValueError(
        f"formato no soportado para guardar datos: {filename!r}. "
        f"Usa uno de: {allowed}."
    )


def validate_save_filename(filename: str) -> None:
    """Comprueba que filename tiene una extensión de guardado admitida.

    Solo valida el nombre: no crea ni escribe ningún archivo.
    """

    _save_kind(filename)


def _data_arrays(results: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Devuelve los arrays x, t y probability de results.

    Si falta alguna de esas claves, avisa por pantalla y devuelve None.
    """

    required = ("x", "t", "probability")

    # Comprobación de completitud de los resultados obtenidos. Idealmente, esta condición no se debe dar nunca.
    if not all(key in results for key in required):
        print(
            "\nNo se guardan datos: el estudio no devuelve x, t y probability."
        )
        return None

    x = np.asarray(results["x"])
    t = np.asarray(results["t"])
    probability = np.asarray(results["probability"])

    # Comprobación de la forma de los resultados. Necesariamente ha de ser (len(t), len(x)) la forma de probability.
    if probability.shape != (len(t), len(x)):
        raise ValueError(
            "La forma de probability debe ser (len(t), len(x)) para guardar los datos."
        )

    return x, t, probability


def _save_csv(
    filepath,
    metadata: dict,
    x: np.ndarray,
    t: np.ndarray,
    probability: np.ndarray,
    compressed: bool,
) -> None:
    """Escribe los datos y los metadatos en filename como CSV.

    Si compressed es True, el CSV se comprime con gzip. La escritura se hace
    por bloques para mantener un uso de memoria acotado, a través de la variable
    rows_per_chunk.
    """

    rows_per_chunk = max(1, 250000 // len(x))

    # Uso de gzip.open en el caso de que el fichero sea un fichero comprimido.
    open_file = gzip.open if compressed else open

    with open_file(filepath, "wt", newline="", encoding="utf-8") as handle:
        write_header = True

        for start in range(0, len(t), rows_per_chunk):
            end = min(start + rows_per_chunk, len(t))

            block = dict(metadata)
            block["t"] = np.repeat(t[start:end], len(x))    # se repiten los valores temporales tantas veces como valores espaciales haya: un instante temporal, varios valores espaciales.
            block["x"] = np.tile(x, end - start)    # repite el array de x (end - start) veces.
            block["probability"] = probability[start:end].reshape(-1)   # bloque de probabilidades

            # Uso de pandas para guardar el bloque como DataFrame
            df = pd.DataFrame(block)

            # transformándolo a csv
            df.to_csv(
                handle,
                index=False,
                header=write_header,
                float_format="%.10g",
            )

            write_header = False


def _save_text(
    filepath,
    metadata: dict,
    x: np.ndarray,
    t: np.ndarray,
    probability: np.ndarray,
) -> None:
    """Escribe en filename una tabla de texto con metadatos, t, x y |psi|^2."""

    rows_per_chunk = max(1, 250_000 // len(x))

    with open(filepath, "w", encoding="utf-8") as handle:
        for key, value in metadata.items():
            handle.write(f"# {key} = {value}\n")

        handle.write("# t x probability\n")

        for start in range(0, len(t), rows_per_chunk):
            end = min(start + rows_per_chunk, len(t))

            block = np.column_stack(
                (
                    np.repeat(t[start:end], len(x)),
                    np.tile(x, end - start),
                    probability[start:end].reshape(-1),
                )
            )

            np.savetxt(handle, block, fmt="%.10g")


def _save_npz(
    filepath,
    metadata: dict,
    x: np.ndarray,
    t: np.ndarray,
    probability: np.ndarray,
) -> None:
    """Guarda en filename un NPZ comprimido con metadatos, x, t y |psi|^2."""

    data_npz = dict(metadata)
    data_npz["x"] = x
    data_npz["t"] = t
    data_npz["probability"] = probability

    np.savez_compressed(filepath, **data_npz)


def save_results(
    results: dict,
    params,
    study: str,
    filename: str,
):
    """Guarda x, t y |psi|^2 en filename, dentro del directorio de la ejecución.

    La extensión de filename decide el formato. Devuelve la ruta escrita, o
    None si el estudio no devolvió los datos necesarios.
    """

    kind = _save_kind(filename)

    arrays = _data_arrays(results)

    if arrays is None:
        return None

    x, t, probability = arrays

    run_dir = get_run_directory()
    metadata = _flatten_parameters(
        params=params,
        study=study,
        run_id=run_dir.name,
    )

    filepath = output_file(filename)

    # Diferentes casos para guardar a través de las funciones individuales
    if kind == "npz":
        _save_npz(filepath, metadata, x, t, probability)
    elif kind == "csv":
        _save_csv(filepath, metadata, x, t, probability, compressed=False)
    elif kind == "csv.gz":
        _save_csv(filepath, metadata, x, t, probability, compressed=True)
    else:
        _save_text(filepath, metadata, x, t, probability)

    print(f"\nResultados guardados en {filepath}")

    return filepath

from dataclasses import fields
import gzip

import numpy as np

from output_paths import get_run_directory, output_file


def print_parameters(params, study_name: str) -> None:
    """
    Imprime los resultados en forma de tabla, agrupados
    visualmente bajo el nombre del estudio.

    Parameters
    ----------
    params : dataclass
        Objeto contenedor de las distintas categorías de parámetros.
    study_name : str
        Nombre del estudio que se muestra como encabezado.

    Returns
    -------
    None
    """
    # Recopilamos los parámetros de todas las categorías.
    rows = []
    for category in fields(params):
        category_params = getattr(params, category.name)
        for parameter in fields(category_params):
            rows.append((category.name, parameter.name, getattr(category_params, parameter.name)))

    # Imprimimos la configuración en formato tabular.
    print(f"\n{'=' * 50}")
    print(study_name)
    print(f"{'=' * 50}")
    print(f"{'Categoría':<15} {'Parámetro':<20} Valor")
    print("-" * 50)
    for category, name, value in rows:
        print(f"{category:<15} {name:<20} {value}")
    print(f"{'=' * 50}\n")


_SAVE_FORMATS = {
    ".csv.gz": "csv.gz",
    ".csv": "csv",
    ".npz": "npz",
    ".txt": "text",
    ".dat": "text",
    ".xyz": "text",
}


def validate_save_filename(filename: str) -> None:
    """Comprueba que filename tiene una extensión de guardado admitida."""
    name = str(filename).lower()
    if not any(name.endswith(suffix) for suffix in _SAVE_FORMATS):
        allowed = ", ".join(_SAVE_FORMATS)
        raise ValueError(f"Formato no soportado: {filename!r}. Usa uno de: {allowed}.")


def _metadata(params, study: str) -> dict:
    """
    Función auxiliar que desempaqueta los distintos campos de los parámetros
    de argumento y los devuelve en un diccionario tras un tratamiento previo.
    """
    grid = params.grid
    wave = params.wave_packet
    barrier = params.barrier
    lattice = params.lattice
    positions = wave.x0_positions or (wave.x0,)
    potential_types = {"free": "none", "barrier": "rectangular", "lattice": "lattice", "dirac": "dirac"}
    potential_count = lattice.n_obstacles if study == "lattice" else (1 if study in {"barrier", "dirac"} else 0)
    return {
        "run_id": get_run_directory().name,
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
        "wave_n_packets": wave.n_packets,
        "wave_x0_positions": " ".join(f"{p:g}" for p in positions),
        "wave_k0": wave.k0,
        "wave_sigma": wave.sigma,
        "barrier_V0": barrier.V0,
        "barrier_x1": barrier.x1,
        "barrier_x2": barrier.x2,
        "barrier_width": barrier.x2 - barrier.x1,
        "lattice_n_obstacles": lattice.n_obstacles,
        "lattice_gap": lattice.gap,
    }


def save_results(results: dict, params, study: str, filename: str):
    """Guarda la densidad y sus metadatos; en NPZ también las poblaciones."""
    validate_save_filename(filename)
    required = ("x", "t", "probability")
    # Iteramos sobre los resultados para comprobar que existen los campos requeridos
    if not all(key in results for key in required):
        print("\nNo se guardan datos: el estudio no devuelve x, t y probability.")
        return None

    # Transformación a arrays y comprobación de forma
    x = np.asarray(results["x"])
    t = np.asarray(results["t"])
    probability = np.asarray(results["probability"])
    if probability.shape != (len(t), len(x)):
        raise ValueError("La forma de probability debe ser (len(t), len(x)).")

    # Obtenemos el path del archivo y los metadatos del estudio
    filepath = output_file(filename)
    metadata = _metadata(params, study)
    if "x1" in results and "x2" in results:
        metadata.update(interaction_x1=results["x1"], interaction_x2=results["x2"])
    # Transformación a minúsculas
    name = str(filename).lower()

    # Caso de guardado .npz
    if name.endswith(".npz"):
        populations = {
            key: results[key]
            for key in ("P_left", "P_region", "P_right", "P_total")
            if key in results
        }
        np.savez_compressed(
            filepath, x=x, t=t, probability=probability, **metadata, **populations,
        )

    # Caso de guardado .csv / .csv.gz
    elif name.endswith(".csv") or name.endswith(".csv.gz"):
        opener = gzip.open if name.endswith(".csv.gz") else open    # lógica del formato empaquetado .gz
        with opener(filepath, "wt", newline="", encoding="utf-8") as handle:
            handle.write(",".join([*metadata.keys(), "t", "x", "probability"]) + "\n")      # encabezado separado por comas

            for i, ti in enumerate(t):
                meta = ",".join(str(metadata[key]) for key in metadata) # cadena de texto con los valores de los metadatos separados por comas
                # Si tenemos metadata = {"study": "barrier","V0": 2.0,"sigma": 1.0 } ->  devuelve meta = "barrier,2.0,1.0"

                # Construimos la matriz de tres columnas > t, x, probability; donde t se extiende para todas las posiciones espaciales
                block = np.column_stack((np.full(len(x), ti), x, probability[i]))
                for row in block:   # se itera sobre cada fila del bloque y se escriben los valores junto con los parámetros, separados por comas
                    handle.write(meta + f",{row[0]:.10g},{row[1]:.10g},{row[2]:.10g}\n")

    # Resto de casos .txt, .dat, .xyz
    else:
        with open(filepath, "w", encoding="utf-8") as handle:
            for key, value in metadata.items():
                handle.write(f"# {key} = {value}\n")    # se escriben los metadatos como comentarios
            handle.write("# t x probability\n")     # encabezado
            for i, ti in enumerate(t):
                for xi, pi in zip(x, probability[i]):
                    handle.write(f"{ti:.10g} {xi:.10g} {pi:.10g}\n")        # escritura normal de datos

    print(f"\nResultados guardados en {filepath}")
    return filepath

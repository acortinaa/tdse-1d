from dataclasses import fields
import numpy as np
import pandas as pd

from output_paths import get_run_directory


def create_grid(params):
    x = np.linspace(
        params.grid.xmin,
        params.grid.xmax,
        params.grid.nx,
    )

    t = np.linspace(
        0,
        params.grid.tf,
        params.grid.nt,
    )

    return x, t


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
    """Devuelve los parámetros de una ejecución en columnas planas."""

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


def save_results_csv(
    results: dict,
    params,
    study: str,
    filename: str | None = None,
) -> None:
    """Guarda x, t, |psi|^2 y los parámetros en un CSV de la ejecución actual."""

    required = ("x", "t", "probability")

    if not all(key in results for key in required):
        print("\nNo se guarda CSV: el estudio no devuelve x, t y probability.")
        return None

    x = np.asarray(results["x"])
    t = np.asarray(results["t"])
    probability = np.asarray(results["probability"])

    if probability.shape != (len(t), len(x)):
        raise ValueError(
            "La forma de probability debe ser (len(t), len(x)) para guardar el CSV."
        )

    run_dir = get_run_directory()
    metadata = _flatten_parameters(
        params=params,
        study=study,
        run_id=run_dir.name,
    )

    n_rows = len(t) * len(x)

    data = {
        key: np.full(n_rows, value)
        for key, value in metadata.items()
    }

    data["t"] = np.repeat(t, len(x))
    data["x"] = np.tile(x, len(t))
    data["probability"] = probability.reshape(-1)

    df = pd.DataFrame(data)

    if filename is None:
        filename = f"results_{run_dir.name}.csv"

    filepath = run_dir / filename

    df.to_csv(
        filepath,
        index=False,
    )

    print(f"\nResultados guardados en {filepath}")

    return filepath

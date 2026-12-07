import argparse
import time
from dataclasses import replace
from functools import partial

from config import Parameters, default_parameters
from output_paths import init_run_directory
from studies import (run_all_studies, run_barrier_height_sweep,
                     run_barrier_lattice_study, run_barrier_study,
                     run_barrier_width_sweep, run_dirac_study,
                     run_free_particle_study)
from utils import print_parameters, save_results, validate_save_filename


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Identificador personalizado del directorio de resultados.",
    )

    parser.add_argument(
        "--save-data",
        "--save_data",
        "--save-results",
        "--save_results",
        dest="save_data",
        type=str,
        default=None,
        metavar="ARCHIVO",
        help=(
            "Guarda x, t y |psi|^2 en ARCHIVO; NPZ incluye las poblaciones si existen. "
            "Formatos: .npz (comprimido), "
            ".csv, .csv.gz, .txt, .dat o .xyz. Por defecto no se guardan datos."
        ),
    )

    parser.add_argument(
        "study",
        choices=[
            "free",
            "barrier",
            "barrier_height_sweep",
            "barrier_width_sweep",
            "lattice",
            "dirac",
            "all",
        ],
    )

    parser.add_argument(
        "--convergence-study",
        "--convergence_study",
        action="store_true",
        help="Calcula la convergencia espacial y temporal en el caso free.",
    )

    parser.add_argument(
        "--animate",
        action="store_true",
        help="Generar una animación de la evolución temporal.",
    )

    parser.add_argument(
        "--number-packets",
        "--number_packets",
        "--packets",
        dest="packets",
        type=int,
        default=None,
        help="Número de paquetes gaussianos (por defecto: 1).",
    )

    parser.add_argument(
        "--x0",
        type=float,
        nargs="+",
        default=None,
        help="Posición inicial x0 de cada paquete. Debe indicar una por paquete.",
    )

    parser.add_argument(
        "--width",
        type=float,
        default=None,
        help="Anchura de la barrera de potencial.",
    )

    parser.add_argument(
        "--n-barriers",
        "--n_barriers",
        dest="n_barriers",
        type=int,
        default=None,
        help="Número de barreras de la red (solo para lattice).",
    )

    parser.add_argument(
        "--gap",
        type=float,
        default=None,
        help="Separación entre barreras de la red (solo para lattice).",
    )

    parser.add_argument(
        "--V0",
        type=float,
        default=None,
        help="Altura (o intensidad) del potencial.",
    )

    parser.add_argument(
        "--x1",
        type=float,
        default=None,
        help="Límite izquierdo de la barrera o posición del potencial de Dirac.",
    )

    parser.add_argument(
        "--x2",
        type=float,
        default=None,
        help="Límite derecho de la barrera rectangular.",
    )

    parser.add_argument(
        "--k0",
        type=float,
        default=None,
        help="Número de onda central de los paquetes.",
    )

    parser.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="Anchura de los paquetes gaussianos.",
    )

    parser.add_argument(
        "--tf",
        type=float,
        default=None,
        help="Tiempo final de la simulación.",
    )

    parser.add_argument(
        "--xmin",
        type=float,
        default=None,
        help="Valor mínimo del dominio espacial.",
    )

    parser.add_argument(
        "--xmax",
        type=float,
        default=None,
        help="Valor máximo del dominio espacial.",
    )

    parser.add_argument(
        "--dx",
        "--dx-target",
        dest="dx_target",
        type=float,
        default=None,
        help="Paso espacial objetivo.",
    )

    parser.add_argument(
        "--dt",
        "--dt-target",
        dest="dt_target",
        type=float,
        default=None,
        help="Paso temporal objetivo.",
    )

    args = parser.parse_args()

    if args.save_data is not None:
        try:
            validate_save_filename(args.save_data)
        except ValueError as error:
            parser.error(str(error))

    base_params = default_parameters()
    packets = (
        args.packets if args.packets is not None else base_params.wave_packet.n_packets
    )
    # Validación de argumentos
    if packets < 1:
        parser.error("--number-packets debe ser un entero positivo.")

    if args.x0 is not None:
        if len(args.x0) != packets:
            parser.error("--x0 debe indicar exactamente una posición por paquete.")
    elif packets > 1:
        parser.error(
            "Debe indicar --x0 con una posición por paquete cuando "
            "--number-packets > 1."
        )

    if args.width is not None:
        if args.width <= 0:
            parser.error("--width debe ser positivo.")

        if args.study not in {"barrier", "lattice"}:
            parser.error("--width solo está disponible para barrier y lattice.")

    if args.n_barriers is not None:
        if args.n_barriers < 1:
            parser.error("--n-barriers debe ser un entero positivo.")

        if args.study != "lattice":
            parser.error("--n-barriers solo está disponible para lattice.")

    if args.gap is not None:
        if args.gap < 0:
            parser.error("--gap no puede ser negativo.")

        if args.study != "lattice":
            parser.error("--gap solo está disponible para lattice.")

    if args.animate and args.study not in {"barrier", "lattice"}:
        parser.error("--animate está disponible para 'barrier' y 'lattice'.")

    if args.tf is not None and args.tf <= 0:
        parser.error("--tf debe ser positivo.")

    if args.dx_target is not None and args.dx_target <= 0:
        parser.error("--dx debe ser positivo.")

    if args.dt_target is not None and args.dt_target <= 0:
        parser.error("--dt debe ser positivo.")

    xmin = args.xmin if args.xmin is not None else base_params.grid.xmin
    xmax = args.xmax if args.xmax is not None else base_params.grid.xmax

    if xmin >= xmax:
        parser.error("--xmin debe ser menor que --xmax.")

    sigma = args.sigma if args.sigma is not None else base_params.wave_packet.sigma

    if sigma <= 0:
        parser.error("--sigma debe ser positivo.")

    if args.x1 is not None and args.x2 is not None and args.x1 >= args.x2:
        parser.error("--x1 debe ser menor que --x2.")

    run_dir = init_run_directory(
        study=args.study,
        run_id=args.run_id,
    )

    print(f"\nDirectorio de resultados: {run_dir}")

    studies = {
        # Usamos partial() de functools: crea una función con un argumento ya
        # fijado bool: convergence_study, explícito en la definición de la
        # función. El valor de este booleano se obtiene directamente de la
        # presencia o no de la flag asociada.
        "free": partial(run_free_particle_study, convergence_study=args.convergence_study),
        "barrier": run_barrier_study,
        "barrier_height_sweep": run_barrier_height_sweep,
        "barrier_width_sweep": run_barrier_width_sweep,
        "lattice": run_barrier_lattice_study,
        "dirac": run_dirac_study,
        "all": run_all_studies,
    }

    # Parámetros de la barrera
    barrier_params = base_params.barrier

    if args.V0 is not None:
        barrier_params = replace(
            barrier_params,
            V0=args.V0,
        )

    if args.x1 is not None:
        barrier_params = replace(
            barrier_params,
            x1=args.x1,
        )

    if args.x2 is not None:
        barrier_params = replace(
            barrier_params,
            x2=args.x2,
        )

    if args.width is not None:
        # Conservamos el centro de la barrera predeterminada.
        center = (barrier_params.x1 + barrier_params.x2) / 2

        barrier_params = replace(
            barrier_params,
            x1=center - args.width / 2,
            x2=center + args.width / 2,
        )

    # Parámetros de la red de barreras
    lattice_params = base_params.lattice

    if args.n_barriers is not None:
        lattice_params = replace(
            lattice_params,
            n_obstacles=args.n_barriers,
        )

    if args.gap is not None:
        lattice_params = replace(
            lattice_params,
            gap=args.gap,
        )

    wave_packet_params = replace(
        base_params.wave_packet,
        n_packets=packets,
        # Modificamos posiciones iniciales en caso de recibir el argumento --x0.
        x0_positions=tuple(args.x0 or ()),
    )

    if args.x0 is not None:
        wave_packet_params.x0 = args.x0[0]

    if args.k0 is not None:
        wave_packet_params = replace(
            wave_packet_params,
            k0=args.k0,
        )

    if args.sigma is not None:
        wave_packet_params = replace(
            wave_packet_params,
            sigma=args.sigma,
        )

    # Definición del diccionario que acumule cambios en el grid por defecto.
    # Posteriormente se desempaquetan y se usa replace() para sustituir dichos
    # valores en los parámetros del caso especificado.
    grid_overrides = {}

    if args.tf is not None:
        grid_overrides["tf"] = args.tf

    if args.xmin is not None:
        grid_overrides["xmin"] = args.xmin

    if args.xmax is not None:
        grid_overrides["xmax"] = args.xmax

    if args.dx_target is not None:
        grid_overrides["dx_target"] = args.dx_target

    if args.dt_target is not None:
        grid_overrides["dt_target"] = args.dt_target

    grid_params = replace(
        base_params.grid, **grid_overrides
    )  # desempaquetamos grid_overrides y reemplazamos

    params = Parameters(
        wave_packet=wave_packet_params,
        grid=grid_params,
        barrier=barrier_params,
        lattice=lattice_params,
    )

    study_names = {
        "free": "PARTÍCULA LIBRE",
        "barrier": "BARRERA DE POTENCIAL",
        "barrier_height_sweep": "BARRIDO DE ALTURA EN BARRERA DE POTENCIAL",
        "barrier_width_sweep": "BARRIDO DE ANCHURA EN BARRERA DE POTENCIAL",
        "lattice": "RED DE BARRERAS",
        "dirac": "POTENCIAL DE DIRAC",
        "all": "TODOS LOS CASOS",
    }

    print_parameters(
        params=params,
        study_name=study_names[args.study],
    )

    start_time_simulation = time.time()

    try:
        results = studies[args.study](params)
    except ValueError as error:
        parser.error(str(error))

    if args.save_data is not None:
        save_results(
            results=results,
            params=params,
            study=args.study,
            filename=args.save_data,
        )

    if args.animate:
        from animations import animate_time_evolution

        animate_time_evolution(
            results,
            case_name=args.study,
        )
    end_time_simulation = time.time()

    # Tiempo de ejecución total
    print(
        f"Tiempo de ejecución:    {(end_time_simulation - start_time_simulation):.4f} segundos"
    )


if __name__ == "__main__":
    main()

from math import erfc, sqrt

import numpy as np

from config import Parameters

from initial_conditions import (
    build_gaussian_packets,
    build_initial_state,
    gaussian_packet,
    resolve_packet_positions,
)
from wave_packet import wave_packet_superposition
from crank_nicolson import crank_nicolson
from potentials import delta_dirac, dirac_position, lattice_intervals, sample_rectangles
from numerical_analysis import numerical_analysis_cranknicolson
from analysis import (
    wavepacket_moments,
    probability_density,
    normalization,
    spatial_populations,
)

from plotting import (
    plot_space_time,
    plot_comparative_sigma_values,
    plot_reflection_transmission,
    plot_barrier_height_sweep,
    plot_barrier_width_sweep,
)


# Funciones auxiliares privadas para la obtención de datos a través de parámetros y la construcción del estado inicial
def _packet_positions(params: Parameters) -> tuple[float, ...]:
    """ Obtiene las posiciones iniciales de los paquetes configurados. """

    wave_packet_params = params.wave_packet

    # Llamamos a la función del módulo initial_conditions para validar si son correctas las posiciones
    return resolve_packet_positions(
        wave_packet_params.x0,
        wave_packet_params.x0_positions,
        wave_packet_params.n_packets,
    )


def _configured_packets(params):
    """ Construye a partir de los parámetros propios de los paquetes de ondas
    indicados a través de la función build_gaussian_packets.
    """
    wave = params.wave_packet
    return build_gaussian_packets(_packet_positions(params), wave.k0, wave.sigma)


def _simulation_grid(params):
    """ Construye a partir de los parámetros de config.py o dados por argparse
    el mallado de puntos equiespaciados. Crea dos vectores uniformemente
    espaciados de xmin a xmax y de tmin a tmax, con pasos de nx y nt dados por
    los parámetros.
    """
    grid = params.grid
    if not np.all(np.isfinite([grid.xmin, grid.xmax, grid.tf, grid.dx_target, grid.dt_target])):
        raise ValueError("Los parámetros de malla deben ser finitos.")
    if grid.xmin >= grid.xmax or min(grid.tf, grid.dx_target, grid.dt_target) <= 0:
        raise ValueError("El dominio debe estar ordenado y tf, dx y dt deben ser positivos.")
    if grid.nx < 3:
        raise ValueError("La malla necesita al menos un nodo espacial interior.")
    return np.linspace(grid.xmin, grid.xmax, grid.nx), np.linspace(0, grid.tf, grid.nt)


# Umbral para advertir de contaminación inicial, no de fin de dispersión.
INITIAL_TAIL_TOLERANCE = 1e-3


def _initial_incidence(x, packets, x1, x2):
    """Determina si la preparación inicial permite identificar un lado incidente.

    Args:
        x: Malla espacial unidimensional, uniforme y creciente, con al menos
            dos nodos. Sus extremos delimitan el dominio de simulación.
        packets: Secuencia de paquetes gaussianos iniciales.
        x1, x2: Límites izquierdo y derecho de la región de interacción.
            Un centro situado justo en un límite se considera dentro.

    Returns:
        tuple: Par ``(side, notices)``. ``side`` es ``"left"`` o ``"right"``
        si hay un solo paquete y supera las comprobaciones; en caso contrario,
        es ``None``. ``notices`` contiene los avisos del diagnóstico.

    Solo se evalúa el estado inicial. Identificar un lado incidente no garantiza
    que la dispersión haya terminado ni que no haya reflexiones de contorno.
    """
    sides = []
    notices = []
    compatible = True

    for i, packet in enumerate(packets, 1):
        center, k0, sigma = packet.center[0], packet.k0[0], packet.sigma[0]

        # Evalúa cada gaussiana por separado sobre la malla, sin interferencia
        # con los demás paquetes de la superposición.
        left, middle, right = spatial_populations(
            x, probability_density(gaussian_packet((x,), packet)), x1, x2,
        )

        # El signo de k0 indica si el paquete se dirige hacia la región:
        # positivo desde la izquierda y negativo desde la derecha.
        if center < x1:
            side, incoming, opposite = "left", k0 > 0, right
        elif center > x2:
            side, incoming, opposite = "right", k0 < 0, left
        else:
            side, incoming, opposite = None, False, 0.0
            notices.append(f"El paquete {i} está inicialmente centrado dentro de la región.")

        if side and incoming:
            sides.append(side)
        elif side:
            reason = "se aleja del potencial" if k0 else "no tiene momento central incidente"
            notices.append(f"El paquete {i} {reason}.")
        compatible = compatible and incoming

        # Comprueba cuánta probabilidad ya está dentro de la región o al otro
        # lado antes de que comience la evolución.
        if middle + opposite > INITIAL_TAIL_TOLERANCE:
            compatible = False
            fraction = f"El paquete {i} tiene inicialmente {middle:.2%} dentro de la región"
            if side:
                fraction += f" y {opposite:.2%} en el exterior opuesto"
            notices.append(fraction + ".")

        # Aunque k0 apunte hacia la región, la gaussiana en momento puede
        # contener una fracción apreciable con el signo contrario.
        wrong_momentum = 0.5 * erfc(sqrt(2) * abs(k0) * sigma)
        if incoming and wrong_momentum > INITIAL_TAIL_TOLERANCE:
            compatible = False
            notices.append(f"El paquete {i} tiene un {wrong_momentum:.2%} de momento contraincidente.")

        # Integra analíticamente las dos colas espaciales que la malla no cubre.
        outside = 0.5 * (
            erfc((center - x[0]) / (sqrt(2) * sigma))
            + erfc((x[-1] - center) / (sqrt(2) * sigma))
        )
        if outside > INITIAL_TAIL_TOLERANCE:
            compatible = False
            notices.append(f"El dominio recorta un {outside:.2%} del paquete inicial {i}.")

    if set(sides) == {"left", "right"}:
        notices.append("Hay incidencia desde ambos lados en una superposición coherente.")
    if len(packets) > 1:
        notices.append("Las poblaciones corresponden al estado combinado de varios paquetes.")

    # Usa como margen mínimo el mayor entre el paso de malla y la anchura
    # inicial del paquete más ancho. Es un criterio de proximidad a las paredes.
    clearance = max(x[1] - x[0], max(packet.sigma[0] for packet in packets))
    if min(x1 - x[0], x[-1] - x2) <= clearance:
        compatible = False
        notices.append(
            "La distancia a una pared es como máximo una anchura inicial del paquete "
            "o un paso de malla. "
            "Las reflexiones de contorno pueden solaparse con la dispersión."
        )

    # No asigna un lado a una superposición, aunque todos los paquetes
    # incidan desde el mismo lado.
    side = sides[0] if compatible and len(packets) == 1 else None
    return side, notices


def _scattering_observables(x, psi, x1, x2, incidence_side, probability=None):
    """Calcula poblaciones y estimaciones de R y T condicionadas a la separación."""
    if probability is None:
        probability = probability_density(psi)
    left, region, right = spatial_populations(x, probability, x1, x2)
    total = normalization(x, psi, probability=probability)
    balance_error = float(np.max(np.abs(left + region + right - total)))
    if incidence_side == "left":
        R_t, T_t = left, right
    elif incidence_side == "right":
        R_t, T_t = right, left
    else:
        R_t = T_t = None
    return {
        "P_left": left,
        "P_region": region,
        "P_right": right,
        "P_total": total,
        "normalization": total,
        "balance_error": balance_error,
        "balance_ok": bool(np.allclose(left + region + right, total, rtol=1e-12, atol=1e-14)),
        "incident_side": incidence_side,
        "scattering_status": "conditional" if incidence_side else "spatial_only",
        # Claves históricas: candidatos condicionales, no coeficientes certificados.
        "R_t": R_t,
        "T_t": T_t,
        "R": float(R_t[-1]) if R_t is not None else None,
        "T": float(T_t[-1]) if T_t is not None else None,
    }


def _print_incidence(incidence_side, notices):
    for notice in notices:
        print(f"AVISO: {notice}")
    if incidence_side is None:
        print("AVISO: esta preparación no permite identificar las poblaciones con R y T convencionales.")
    else:
        reflected, transmitted = (
            ("izquierda", "derecha") if incidence_side == "left" else ("derecha", "izquierda")
        )
        print(
            f"Incidencia desde la {reflected}: R se estimaría en la {reflected}"
            f" y T en la {transmitted}."
        )
        print(
            "AVISO: verifique que la dispersión ha terminado y que no hay retorno de las paredes "
            "variando el tiempo y el dominio antes de interpretar estas poblaciones como R y T."
        )


def _print_populations(result, prefix=""):
    left, region, right, total = (
        result[key][-1] for key in ("P_left", "P_region", "P_right", "P_total")
    )
    print(
        f"{prefix}P izquierda = {left:.6f} | P región = {region:.6f} | "
        f"P derecha = {right:.6f} | P total = {total:.6f}"
    )
    if not result["balance_ok"]:
        print(f"AVISO: el balance difiere de la norma en hasta {result['balance_error']:.3e}.")


# CASO 1: Partícula libre
def run_free_particle_study(params: Parameters, *, convergence_study: bool = False):
    x, t = _simulation_grid(params)
    positions = _packet_positions(params)

    # Solución analítica de la superposición
    psi_analytical = np.array(
        [
            wave_packet_superposition(
                x,
                ti,
                x0_positions=positions,
                k0=params.wave_packet.k0,
                sigma=params.wave_packet.sigma,
            )
            for ti in t
        ]
    )

    # Crank-Nicolson
    V = np.zeros_like(x)

    psi_numerical = crank_nicolson(
        x,
        t,
        psi_analytical[0],
        V,
    )

    # Comprobamos la posición media y la anchura del paquete
    x_mean, sigma_x = wavepacket_moments(
        x,
        psi_numerical,
    )

    # Soluciones analíticas
    if len(positions) == 1:
        x_mean_analytical = positions[0] + params.wave_packet.k0 * t

        sigma = params.wave_packet.sigma

        sigma_x_analytical = sigma * np.sqrt(1 + t**2 / (4 * sigma**4))
    else:
        x_mean_analytical, sigma_x_analytical = wavepacket_moments(
            x,
            psi_analytical,
        )

    # Errores máximos
    mean_error = np.max(np.abs(x_mean - x_mean_analytical))

    sigma_error = np.max(np.abs(sigma_x - sigma_x_analytical))

    print(f"Error máximo en posición media: {mean_error:.6e}")
    print(f"Error máximo en anchura: {sigma_error:.6e}")

    # Comparamos la anchura numérica con la analítica
    plot_comparative_sigma_values(
        t,
        sigma_x,
        sigma_x_analytical,
    )

    # Análisis del error y convergencia
    df_analysis, df_spatial, df_temporal = numerical_analysis_cranknicolson(
        x,
        t,
        psi_analytical,
        psi_numerical,
        params=params,
        PLOT_CONDITION=True,
        convergence_study=convergence_study,
    )

    # Calculamos la probabilidad
    probability = probability_density(
        psi_numerical,
    )

    # Comprobamos la normalización
    norm = df_analysis["normalization"].to_numpy()

    print(f"\nNormalización inicial: {norm[0]:.6f}")
    print(f"Normalización final: {norm[-1]:.6f}")
    print(f"Error L2 final: {df_analysis['error_L2'].iloc[-1]:.6e}")

    # Representamos la evolución temporal de la densidad de probabilidad
    plot_space_time(
        x,
        t,
        probability,
        [],
        [],
        study_case="free",
    )

    return {
        "x": x,
        "t": t,
        "V": V,
        "psi_analytical": psi_analytical,
        "psi_numerical": psi_numerical,
        "probability": probability,
        "normalization": norm,
        "analysis": df_analysis,
        "spatial_convergence": df_spatial,
        "temporal_convergence": df_temporal,
    }


def _run_scattering_study(params, case_name, *, n_obstacles=1, gap=0.0):
    """Simula la dispersión de paquetes de onda y representa sus resultados.

    Args:
        params (Parameters): Configuración de la malla, el potencial y los
            paquetes de onda iniciales.
        case_name (str): Tipo de estudio y etiqueta para la gráfica
            espaciotemporal. «dirac» selecciona una delta de Dirac; los demás
            casos usan obstáculos rectangulares.
        n_obstacles (int): Número de obstáculos rectangulares. Por defecto, 1.
        gap (float): Separación entre obstáculos rectangulares consecutivos.
            Por defecto, 0.0. No se usa en el caso «dirac».

    Returns:
        dict: Mallas ``x`` y ``t``, potencial muestreado ``V``, evolución
        ``psi``, densidad de probabilidad y geometría de los obstáculos.
        Incluye las poblaciones por región, la norma y el diagnóstico de
        balance. Las estimaciones ``R_t``, ``T_t`` y sus valores finales
        ``R`` y ``T`` son ``None`` si no se identifica un lado incidente.
        Si se identifica, siguen siendo condicionales: la función no verifica
        que la dispersión haya terminado ni que no haya retorno de las paredes.

    Imprime el diagnóstico de incidencia y las poblaciones finales, y genera
    gráficas de la densidad espaciotemporal y las poblaciones por región.
    """
    # Construye las mallas uniformes de espacio y tiempo.
    x, t = _simulation_grid(params)     # función auxiliar definida antes
    barrier = params.barrier            # parámetros de la configuracióñ de barrera

    # Muestrea el potencial sobre la malla espacial según el tipo de estudio.
    if case_name == "dirac":
        # La delta se sitúa en un nodo interior y se representa por un intervalo puntual.
        position = dirac_position(x, barrier.x1)
        intervals = ((position, position),)     # un único intervalo con inicio = fin
        V = delta_dirac(x, barrier.V0, position)
        if position != barrier.x1:
            print(f"AVISO: posición de Dirac ajustada al nodo interior más cercano: {position}")
    else:
        # Calcula los intervalos de los obstáculos antes de muestrear su potencial.
        intervals = lattice_intervals(barrier.x1, barrier.x2, n_obstacles, gap)
        V = sample_rectangles(x, barrier.V0, intervals)

    # La región de interacción abarca desde el primer obstáculo hasta el último,
    # incluidos los huecos entre ellos.
    # Se recuerda que intervals es tuple(tuple([float,float])).
    x1, x2 = intervals[0][0], intervals[-1][1]
    packets = _configured_packets(params)  # a través de los parámetros genera los paquetes de onda

    # Determina si la preparación permite identificar un lado de incidencia
    # y muestra los avisos antes de iniciar la evolución.
    incidence_side, notices = _initial_incidence(x, packets, x1, x2)
    _print_incidence(incidence_side, notices)

    # Construye el estado inicial en la malla, evoluciona con Crank–Nicolson
    # y calcula la densidad de probabilidad |psi|² en cada instante.
    psi0 = build_initial_state((x,), packets)
    psi = crank_nicolson(x, t, psi0, V)
    probability = probability_density(psi)

    # Integra la densidad por regiones, comprueba el balance con la norma
    # y adjunta los datos de la simulación al resultado.
    result = _scattering_observables(x, psi, x1, x2, incidence_side, probability)
    result.update(
        x=x, t=t, V=V, psi=psi, probability=probability,
        x1=x1, x2=x2, intervals=intervals, V0=barrier.V0,
    )

    # Resume las poblaciones del último instante y el mayor desajuste de balance.
    print(f"Región de interacción = [{x1:g}, {x2:g}]")
    _print_populations(result)
    print(f"Máxima diferencia entre balance y norma: {result['balance_error']:.3e}")

    # Marca los límites de cada obstáculo en la gráfica espaciotemporal.
    starts, ends = zip(*intervals)
    plot_space_time(x, t, probability, starts, ends, study_case=case_name)

    # Grafica las poblaciones espaciales sin etiquetarlas como R y T definitivos.
    plot_reflection_transmission(
        t, result["P_left"], result["P_right"],
        P_region=result["P_region"], P_total=result["P_total"],
    )
    return result


def run_barrier_study(params: Parameters):
    return _run_scattering_study(params, "barrier")


def run_barrier_lattice_study(params: Parameters):
    result = _run_scattering_study(
        params, "lattice", n_obstacles=params.lattice.n_obstacles, gap=params.lattice.gap,
    )
    result.update(n_obstacles=params.lattice.n_obstacles, gap=params.lattice.gap)
    return result


def run_dirac_study(params: Parameters):
    result = _run_scattering_study(params, "dirac")
    result["x0"] = result["x1"]
    return result


def _run_barrier_sweep(params, cases, labels):
    x, t = _simulation_grid(params)
    packets = _configured_packets(params)
    psi0 = build_initial_state((x,), packets)
    rows = []
    reported = set()
    for (V0, x1, x2), label in zip(cases, labels):
        intervals = lattice_intervals(x1, x2, 1, 0.0)
        V = sample_rectangles(x, V0, intervals)
        x1, x2 = intervals[0]
        incidence_side, notices = _initial_incidence(x, packets, x1, x2)
        diagnosis = (incidence_side, tuple(notices))
        if diagnosis not in reported:
            _print_incidence(incidence_side, notices)
            reported.add(diagnosis)

        psi_final = crank_nicolson(x, t, psi0, V)[-1:].copy()
        row = _scattering_observables(x, psi_final, x1, x2, incidence_side)
        _print_populations(row, prefix=f"{label} | ")
        rows.append(row)

    result = {
        key: np.array([row[key][-1] for row in rows])
        for key in ("P_left", "P_region", "P_right", "P_total", "normalization")
    }
    for key in ("R", "T"):
        result[key] = np.array([np.nan if row[key] is None else row[key] for row in rows])
    result["R_plus_T"] = result["R"] + result["T"]
    return result


def run_barrier_height_sweep(params: Parameters):
    barrier = params.barrier
    values = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    result = _run_barrier_sweep(
        params, ((V0, barrier.x1, barrier.x2) for V0 in values),
        (f"V0 = {V0:.2f}" for V0 in values),
    )
    plot_barrier_height_sweep(
        values, result["P_left"], result["P_right"], E0=params.wave_packet.k0**2 / 2,
        P_region=result["P_region"], P_total=result["P_total"],
    )
    result["V0"] = values
    return result


def run_barrier_width_sweep(params: Parameters):
    barrier = params.barrier
    values = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])
    # Comprobamos también la geometría base antes de variar su anchura.
    lattice_intervals(barrier.x1, barrier.x2, 1, 0.0)
    center = (barrier.x1 + barrier.x2) / 2
    result = _run_barrier_sweep(
        params, ((barrier.V0, center - width / 2, center + width / 2) for width in values),
        (f"Anchura = {width:.2f}" for width in values),
    )
    plot_barrier_width_sweep(
        values, result["P_left"], result["P_right"], barrier.V0,
        P_region=result["P_region"], P_total=result["P_total"],
    )
    result.update(width=values, V0=barrier.V0)
    return result


def run_all_studies(params: Parameters):
    raise (
        NotImplementedError(
            "Agrupación aun no implementada. \
            Lanzar simulaciones por separado o mediante el script run_cases.sh."
        )
    )
    # run_free_particle_study(params)
    # run_barrier_study(params)
    # run_barrier_lattice_study(params)

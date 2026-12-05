import numpy as np

from config import Parameters

from initial_conditions import (
    build_gaussian_packets,
    build_initial_state,
    resolve_packet_positions,
)
from wave_packet import wave_packet_superposition
from crank_nicolson import crank_nicolson
from potentials import rectangular_barrier, delta_dirac, barrier_lattice
from numerical_analysis import numerical_analysis_cranknicolson
from analysis import (
    wavepacket_moments,
    probability_density,
    normalization,
    reflection_transmission_over_time,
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
    """Obtiene las posiciones iniciales de los paquetes configurados."""

    wave_packet_params = params.wave_packet

    # Llamamos a la función del módulo initial_conditions para validar si son correctas las posiciones
    return resolve_packet_positions(
        wave_packet_params.x0,
        wave_packet_params.x0_positions,
        wave_packet_params.n_packets,
    )


def _build_initial_state(
    x: np.ndarray,
    params: Parameters,
) -> np.ndarray:
    """Construye la superposición normalizada de todos los paquetes."""

    wave_packet_params = params.wave_packet

    # Llamamos a la función del módulo initial_conditions para construir a
    # partir de las posiciones y los parámetros los paquetes de onda asociados
    packets = build_gaussian_packets(
        _packet_positions(params),
        wave_packet_params.k0,
        wave_packet_params.sigma,
    )

    return build_initial_state(
        coords=(x,),
        packets=packets,
    )


### CASOS DE ESTUDIO ###
# CASO 1: Partícula libre
def run_free_particle_study(
    params: Parameters,
):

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


# CASO 2: Barrera simple
def run_barrier_study(
    params: Parameters,
):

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

    # Generamos el potencial
    V = rectangular_barrier(
        x,
        params.barrier.V0,
        params.barrier.x1,
        params.barrier.x2,
    )

    # Generamos la superposición inicial de paquetes
    psi0 = _build_initial_state(x, params)

    # Crank-Nicolson
    psi = crank_nicolson(
        x,
        t,
        psi0,
        V,
    )

    # Calculamos la probabilidad
    probability = probability_density(
        psi,
    )

    # Comprobamos la normalización
    norm = normalization(
        x,
        psi,
        probability=probability,
    )

    # Calculamos reflexión y transmisión durante toda la evolución
    R_t, T_t = reflection_transmission_over_time(
        x,
        t,
        psi,
        params.barrier.x1,
        params.barrier.x2,
        probability=probability,
    )
    R = float(R_t[-1])
    T = float(T_t[-1])

    # Probabilidad dentro de la región de la barrera
    middle = (x >= params.barrier.x1) & (x <= params.barrier.x2)

    P_middle = np.trapezoid(
        probability[-1, middle],
        x[middle],
    )

    print(f"Normalización final: {norm[-1]:.6f}")
    print(f"R = {R:.6f}")
    print(f"T = {T:.6f}")
    print(f"Región de la barrera = [{params.barrier.x1}, {params.barrier.x2}]")
    print(f"  +--> P en la región de la barrera = {P_middle:.6f}")
    print(f"R + T = {R + T:.6f}")
    print(f"R + T + P_middle = {R + T + P_middle:.6f}")

    plot_space_time(
        x,
        t,
        probability,
        [params.barrier.x1],
        [params.barrier.x2],
        study_case="barrier",
    )

    plot_reflection_transmission(
        t,
        R_t,
        T_t,
    )

    return {
        "x": x,
        "t": t,
        "V": V,
        "psi": psi,
        "probability": probability,
        "normalization": norm,
        "R": R,
        "T": T,
        "R_t": R_t,
        "T_t": T_t,
        "x1": params.barrier.x1,
        "x2": params.barrier.x2,
        "V0": params.barrier.V0,
    }

# CASO 3: Barrido por altura
def run_barrier_height_sweep(
    params: Parameters,
):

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

    # Generamos la superposición inicial de paquetes
    psi0 = _build_initial_state(x, params)

    # Valores de la altura de la barrera
    V0_values = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])

    R_values = []
    T_values = []

    for V0 in V0_values:
        # Generamos el potencial
        V = rectangular_barrier(
            x,
            V0,
            params.barrier.x1,
            params.barrier.x2,
        )

        # Crank-Nicolson
        psi = crank_nicolson(
            x,
            t,
            psi0,
            V,
        )

        # Calculamos reflexión y transmisión en el instante final
        R_t, T_t = reflection_transmission_over_time(
            x,
            t[-1:],
            psi[-1:],
            params.barrier.x1,
            params.barrier.x2,
        )
        R = float(R_t[-1])
        T = float(T_t[-1])

        R_values.append(R)
        T_values.append(T)

        print(f"V0 = {V0:4.1f} | R = {R:.6f} | T = {T:.6f} | R + T = {R + T:.6f}")

        # Liberamos la memoria antes de la siguiente simulación
        del psi

    R_values = np.asarray(R_values)
    T_values = np.asarray(T_values)

    # Representamos los resultados
    plot_barrier_height_sweep(
        V0_values,
        R_values,
        T_values,
        E0=params.wave_packet.k0**2 / 2,
    )

    return {
        "V0": V0_values,
        "R": R_values,
        "T": T_values,
        "R_plus_T": R_values + T_values,
    }


# CASO 4: Barrido por anchura
def run_barrier_width_sweep(
    params: Parameters,
):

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

    # Generamos la superposición inicial de paquetes
    psi0 = _build_initial_state(x, params)

    # Anchuras de la barrera
    width_values = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0])

    # Mantenemos fijo el centro de la barrera
    barrier_center = (params.barrier.x1 + params.barrier.x2) / 2

    V0 = params.barrier.V0

    R_values = []
    T_values = []
    norm_values = []

    for width in width_values:
        x1 = barrier_center - width / 2
        x2 = barrier_center + width / 2

        # Generamos el potencial
        V = rectangular_barrier(
            x,
            V0,
            x1,
            x2,
        )

        # Crank-Nicolson
        psi = crank_nicolson(
            x,
            t,
            psi0,
            V,
        )

        # Calculamos reflexión y transmisión en el instante final
        R_t, T_t = reflection_transmission_over_time(
            x,
            t[-1:],
            psi[-1:],
            x1,
            x2,
        )
        R = float(R_t[-1])
        T = float(T_t[-1])

        # Comprobamos la normalización final
        norm_final = np.trapezoid(
            np.abs(psi[-1]) ** 2,
            x,
        )

        R_values.append(R)
        T_values.append(T)
        norm_values.append(norm_final)

        print(
            f"Anchura = {width:.2f} | "
            f"R = {R:.6f} | "
            f"T = {T:.6f} | "
            f"R + T = {R + T:.6f} | "
            f"N = {norm_final:.6f}"
        )

        # Liberamos la memoria antes de la siguiente simulación
        del psi

    R_values = np.asarray(R_values)
    T_values = np.asarray(T_values)

    plot_barrier_width_sweep(
        width_values,
        R_values,
        T_values,
        V0,
    )

    return {
        "width": width_values,
        "R": R_values,
        "T": T_values,
        "R_plus_T": R_values + T_values,
        "normalization": np.asarray(norm_values),
        "V0": V0,
    }


# CASO 5: Red de barreras
def run_barrier_lattice_study(
    params: Parameters,
):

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

    barrier_width = params.barrier.x2 - params.barrier.x1

    period = barrier_width + params.lattice.gap

    x1_list = [
        params.barrier.x1 + i * period for i in range(params.lattice.n_obstacles)
    ]
    x2_list = [x1 + barrier_width for x1 in x1_list]

    # Generamos el potencial
    V = barrier_lattice(
        x=x,
        V0=params.barrier.V0,
        x1=params.barrier.x1,
        x2=params.barrier.x2,
        n_obstacles=params.lattice.n_obstacles,
        gap=params.lattice.gap,
    )

    # Generamos la superposición inicial de paquetes
    psi0 = _build_initial_state(x, params)

    # Crank-Nicolson
    psi = crank_nicolson(
        x,
        t,
        psi0,
        V,
    )

    # Calculamos la probabilidad
    probability = probability_density(
        psi,
    )

    # Comprobamos la normalización
    norm = normalization(
        x,
        psi,
        probability=probability,
    )

    # Límites exteriores de la red de barreras
    x1_first = x1_list[0]
    x2_last = x2_list[-1]

    # Calculamos reflexión y transmisión durante toda la evolución
    R_t, T_t = reflection_transmission_over_time(
        x,
        t,
        psi,
        x1=x1_first,
        x2=x2_last,
        probability=probability,
    )
    R = float(R_t[-1])
    T = float(T_t[-1])

    print(f"Normalización final: {norm[-1]:.6f}")
    print(f"R = {R:.6f}")
    print(f"T = {T:.6f}")
    print(f"R + T = {R + T:.6f}")

    plot_space_time(x, t, probability, x1_list, x2_list, study_case="lattice")

    plot_reflection_transmission(
        t,
        R_t,
        T_t,
    )

    return {
        "x": x,
        "t": t,
        "V": V,
        "psi": psi,
        "probability": probability,
        "normalization": norm,
        "R": R,
        "T": T,
        "R_t": R_t,
        "T_t": T_t,
        "x1": x1_first,
        "x2": x2_last,
        "V0": params.barrier.V0,
        "n_obstacles": params.lattice.n_obstacles,
        "gap": params.lattice.gap,
    }


# CASO 6: Potencial de Dirac único
def run_dirac_study(
    params: Parameters,
):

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

    x0 = params.barrier.x1

    # delta_dirac requiere que x0 coincida exactamente con un punto de la malla.
    if not np.any(np.isclose(x, x0)):
        x0 = float(x[np.argmin(np.abs(x - x0))])
        print(f"AVISO: posición de Dirac ajustada al punto de malla más cercano: {x0}")

    V = delta_dirac(
        x,
        params.barrier.V0,
        x0,
    )

    # Generamos la superposición inicial de paquetes
    psi0 = _build_initial_state(x, params)

    # Crank-Nicolson
    psi = crank_nicolson(
        x,
        t,
        psi0,
        V,
    )

    probability = probability_density(
        psi,
    )

    norm = normalization(
        x,
        psi,
        probability=probability,
    )

    R_t, T_t = reflection_transmission_over_time(
        x,
        t,
        psi,
        x0,
        x0,
        probability=probability,
    )
    R = float(R_t[-1])
    T = float(T_t[-1])

    print(f"Normalización final: {norm[-1]:.6f}")
    print(f"R = {R:.6f}")
    print(f"T = {T:.6f}")
    print(f"R + T = {R + T:.6f}")
    print(f"Posición del potencial de Dirac: {x0}")

    plot_space_time(
        x,
        t,
        probability,
        [],
        [],
        study_case="dirac",
    )

    plot_reflection_transmission(
        t,
        R_t,
        T_t,
    )

    return {
        "x": x,
        "t": t,
        "V": V,
        "psi": psi,
        "probability": probability,
        "normalization": norm,
        "R": R,
        "T": T,
        "R_t": R_t,
        "T_t": T_t,
        "x0": x0,
        "V0": params.barrier.V0,
    }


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

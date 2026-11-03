from output_paths import get_run_directory
import numpy as np
import matplotlib.pyplot as plt
from wave_packet import wave_packet_superposition
from crank_nicolson import crank_nicolson
import pandas as pd

from config import Parameters
from initial_conditions import resolve_packet_positions


def _analytical_wavefunction(
    x: np.ndarray,
    t: float,
    params: Parameters,
) -> np.ndarray:
    """Inicializa la función de onda analítica de la superposición."""

    wave_packet_params = params.wave_packet

    positions = resolve_packet_positions(
        wave_packet_params.x0,
        wave_packet_params.x0_positions,
        wave_packet_params.n_packets,
    )

    return wave_packet_superposition(
        x,
        t,
        x0_positions=positions,
        k0=wave_packet_params.k0,
        sigma=wave_packet_params.sigma,
    )


def _l2_error(
    x: np.ndarray,
    psi_numerica: np.ndarray,
    psi_referencia: np.ndarray,
) -> float:
    """Devuelve el error L2 entre solución numérica y de referencia"""

    return float(
        np.sqrt(
            np.trapezoid(
                np.abs(psi_numerica - psi_referencia) ** 2,
                x,
            )
        )
    )


def _convergence_order(
    df: pd.DataFrame,
    resolution_column: str,
) -> float:
    """Calcula el orden de convergencia y lo añade a un Dataframe"""

    resolution = df[resolution_column].to_numpy()
    error = df["error_L2"].to_numpy()

    valid = (
        np.isfinite(resolution) & np.isfinite(error) & (resolution > 0) & (error > 0)
    )

    if np.count_nonzero(valid) < 2:
        return np.nan

    return float(
        np.polyfit(
            np.log(resolution[valid]),
            np.log(error[valid]),
            1,
        )[0]
    )


def numerical_analysis_cranknicolson(
    x: np.ndarray,
    t: np.ndarray,
    psi_analitica: np.ndarray,
    psi_numerica: np.ndarray,
    params: Parameters,
    PLOT_CONDITION: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Realiza el análisis numérico completo siguiendo el esquema de Crank-Nicolson y comparándolo con la solución analítica"""

    # Error L2 y normalización durante la simulación

    error_l2 = np.sqrt(
        np.trapezoid(
            np.abs(psi_numerica - psi_analitica) ** 2,
            x,
            axis=1,
        )
    )

    normalization = np.trapezoid(
        np.abs(psi_numerica) ** 2,
        x,
        axis=1,
    )

    df_analysis = pd.DataFrame(
        {
            "t": t,
            "error_L2": error_l2,
            "normalization": normalization,
        }
    )

    # Parámetros físicos y dominio del estudio

    xmin = params.grid.xmin
    xmax = params.grid.xmax
    tf = params.grid.tf

    # Comprobamos si el dominio contiene el paquete durante la evolución

    wave_packet_params = params.wave_packet

    positions = resolve_packet_positions(
        wave_packet_params.x0,
        wave_packet_params.x0_positions,
        wave_packet_params.n_packets,
    )

    k0 = wave_packet_params.k0
    sigma = wave_packet_params.sigma

    sigma_final = sigma * np.sqrt(1 + tf**2 / (4 * sigma**4))

    for index, x0 in enumerate(positions):
        k0_i = k0 if index % 2 == 0 else -k0
        x_mean_final = x0 + k0_i * tf

        if (
            xmin > x_mean_final - 5 * sigma_final
            or xmax < x_mean_final + 5 * sigma_final
        ):
            print(
                "\nAVISO: el dominio espacial puede ser demasiado "
                "pequeño para contener alguno de los paquetes de ondas hasta tf."
            )
            break

    # Resoluciones utilizadas en los experimentos de convergencia

    nx_max = max(params.grid.nx, 800)
    nt_max = max(params.grid.nt, 2000)

    # Convergencia espacial

    nx_values = sorted(
        {max(100, int(round(nx_max * factor))) for factor in (0.125, 0.25, 0.5, 1.0)}
    )

    spatial_results = []

    # Mantenemos fijo el paso temporal para estudiar la dependencia espacial

    nt_spatial = nt_max

    t_spatial = np.linspace(
        0,
        tf,
        nt_spatial,
    )

    for nx_test in nx_values:

        x_test = np.linspace(
            xmin,
            xmax,
            nx_test,
        )

        psi0_test = _analytical_wavefunction(
            x_test,
            0,
            params,
        )

        V_test = np.zeros_like(x_test)

        psi_numerica_test = crank_nicolson(
            x_test,
            t_spatial,
            psi0_test,
            V_test,
        )

        psi_analitica_final = _analytical_wavefunction(
            x_test,
            tf,
            params,
        )

        error = _l2_error(
            x_test,
            psi_numerica_test[-1],
            psi_analitica_final,
        )

        spatial_results.append(
            {
                "Nx": nx_test,
                "dx": x_test[1] - x_test[0],
                "error_L2": error,
            }
        )

    df_spatial = pd.DataFrame(spatial_results)

    # Orden de convergencia espacial

    spatial_order = _convergence_order(
        df_spatial,
        "dx",
    )

    # Convergencia temporal

    # Mantenemos fija la malla espacial

    nx_temporal = nx_max

    x_test = np.linspace(
        xmin,
        xmax,
        nx_temporal,
    )

    psi0_test = _analytical_wavefunction(
        x_test,
        0,
        params,
    )

    V_test = np.zeros_like(x_test)

    # Solución de referencia con una resolución temporal más fina

    nt_reference = max(
        2 * nt_max,
        4000,
    )

    t_reference = np.linspace(
        0,
        tf,
        nt_reference,
    )

    psi_reference = crank_nicolson(
        x_test,
        t_reference,
        psi0_test,
        V_test,
    )[-1]

    nt_values = sorted(
        {
            max(100, int(round(nt_max * factor)))
            for factor in (0.125, 0.25, 0.5, 0.75, 1.0)
        }
    )

    temporal_results = []

    for nt_test in nt_values:

        t_test = np.linspace(
            0,
            tf,
            nt_test,
        )

        psi_numerica_test = crank_nicolson(
            x_test,
            t_test,
            psi0_test,
            V_test,
        )

        error = _l2_error(
            x_test,
            psi_numerica_test[-1],
            psi_reference,
        )

        temporal_results.append(
            {
                "Nt": nt_test,
                "dt": t_test[1] - t_test[0],
                "error_L2": error,
            }
        )

    df_temporal = pd.DataFrame(temporal_results)

    # Orden de convergencia temporal

    temporal_order = _convergence_order(
        df_temporal,
        "dt",
    )

    # Resultados

    print("\nAnálisis durante la simulación:")
    print(df_analysis)

    print("\nConvergencia espacial:")
    print(df_spatial)
    print(f"Orden espacial aproximado: {spatial_order:.2f}")

    print("\nConvergencia temporal:")
    print(df_temporal)
    print(f"Orden temporal aproximado: {temporal_order:.2f}")

    # Representación gráfica

    if PLOT_CONDITION:

        get_run_directory().mkdir(
            parents=True,
            exist_ok=True,
        )

        # Error L2 frente al tiempo

        fig, ax = plt.subplots()

        ax.plot(
            df_analysis["t"],
            df_analysis["error_L2"],
            linestyle="--",
            color="black",
        )

        ax.set_title(r"Error $L_2$ frente al tiempo")
        ax.set_xlabel("$t$")
        ax.set_ylabel(r"Error $L_2$")

        fig.tight_layout()
        fig.savefig(
            get_run_directory() / "errorL2_t.pdf",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        # Convergencia espacial

        fig, ax = plt.subplots()

        ax.loglog(
            df_spatial["dx"],
            df_spatial["error_L2"],
            linestyle="None",
            marker="s",
            markerfacecolor="white",
            markeredgecolor="black",
        )

        ax.set_title(rf"Convergencia espacial ($p \approx {spatial_order:.2f}$)")

        ax.set_xlabel(r"$\Delta x$")
        ax.set_ylabel(r"Error $L_2$")

        fig.tight_layout()
        fig.savefig(
            get_run_directory() / "convergenciaespacial.pdf",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

        # Convergencia temporal

        fig, ax = plt.subplots()

        ax.loglog(
            df_temporal["dt"],
            df_temporal["error_L2"],
            linestyle="None",
            marker="s",
            markerfacecolor="white",
            markeredgecolor="black",
        )

        ax.set_title(rf"Convergencia temporal ($p \approx {temporal_order:.2f}$)")

        ax.set_xlabel(r"$\Delta t$")
        ax.set_ylabel(r"Error $L_2$")

        fig.tight_layout()
        fig.savefig(
            get_run_directory() / "convergenciatemporal.pdf",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    return df_analysis, df_spatial, df_temporal

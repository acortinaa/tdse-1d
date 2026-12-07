from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import Parameters
from crank_nicolson import crank_nicolson
from initial_conditions import resolve_packet_positions
from output_paths import output_file
from wave_packet import wave_packet_superposition


def _squared_norm(x: np.ndarray, psi: np.ndarray) -> np.ndarray | np.floating:
    return np.trapezoid(np.abs(psi) ** 2, x)


def _resolutions(base: int, factors: tuple[float, ...]) -> list[int]:
    """Devuelve resoluciones únicas en orden ascendente.

    Aplica cada factor al tamaño de referencia y redondea a un mínimo de
    100 puntos o intervalos, según la magnitud de entrada.
    """
    return sorted({max(100, round(base * factor)) for factor in factors})


def _convergence_fit(df: pd.DataFrame, column: str) -> tuple[float, float]:
    """Ajusta log(error_L2) frente a log del paso de malla.

    Devuelve la pendiente y la ordenada en el origen usando pares finitos
    y positivos. Ambos valores son NaN si hay menos de dos pares válidos.
    """
    step = df[column].to_numpy()
    error = df["error_L2"].to_numpy()
    valid = np.isfinite(step) & np.isfinite(error) & (step > 0) & (error > 0)
    if np.count_nonzero(valid) < 2:
        return np.nan, np.nan
    order, intercept = np.polyfit(np.log(step[valid]), np.log(error[valid]), 1)
    return float(order), float(intercept)


def _plot_error(
    df: pd.DataFrame,
    column: str,
    xlabel: str,
    title: str,
    filename: str,
    *,  # indica que necesariamente los siguientes parámetros han de ser pasados por nombre
    logarithmic: bool = False,
    fit_curve: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Guarda una gráfica del error L2 en función del tiempo o del paso de malla.

    Parameters
    ----------
    df : pd.DataFrame
        Tabla con los datos del eje horizontal y la columna ``error_L2``.
    column : str
        Columna del eje horizontal. Puede ser ``t``, ``dx`` o ``dt``.
    xlabel : str
        Etiqueta del eje horizontal.
    title : str
        Título de la gráfica.
    filename : str
        Nombre del archivo de salida, incluida la extensión. Los nombres
        relativos se guardan en el directorio de la ejecución.
    logarithmic : bool, optional
        Con ``True`` usa escala logarítmica en ambos ejes para la convergencia.
        Por defecto usa escala lineal. Se pasa por nombre.
    fit_curve : tuple de np.ndarray, optional
        Pasos y errores ajustados para dibujar la recta en la gráfica logarítmica.
    """
    fig, ax = plt.subplots()
    if logarithmic:
        # Cada cuadrado representa una resolución de malla.
        ax.loglog(
            df[column], df["error_L2"], linestyle="None", marker="s",
            markerfacecolor="white", markeredgecolor="black",
        )
        if fit_curve is not None:
            ax.loglog(*fit_curve, linestyle="--", color="black", label="Ajuste")
            ax.set_xticks(df[column], labels=[f"{step:.4g}" for step in df[column]])
            ax.legend()
    else:
        # La línea discontinua une los errores de instantes sucesivos.
        ax.plot(df[column], df["error_L2"], linestyle="--", color="black")

    ax.set(title=title, xlabel=xlabel, ylabel=r"Error $L_2$")
    fig.tight_layout()
    fig.savefig(output_file(filename), dpi=300, bbox_inches="tight")

    plt.close(fig)


def numerical_analysis_cranknicolson(
    x: np.ndarray,
    t: np.ndarray,
    psi_analitica: np.ndarray,
    psi_numerica: np.ndarray,
    params: Parameters,
    PLOT_CONDITION: bool = True,
    *,
    convergence_study: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Devuelve error y norma por instante y las tablas de convergencia.

    Las soluciones de entrada tienen forma ``(nt, nx)``. Las tablas de
    convergencia recogen el error final al refinar la malla espacial o temporal.
    Con ``convergence_study=False`` se devuelve el análisis por instante y
    dos tablas de convergencia vacías. ``PLOT_CONDITION`` habilita los PDF.
    """
    # Construye un DataFrame con los datos de t, normalization, error_L2
    df_analysis = pd.DataFrame(
        {
            "t": t,
            # Integra |psi_numerica|² en el espacio para cada instante.
            "normalization": _squared_norm(x, psi_numerica),
            # La función de onda argumento es la diferencia entre la numérica y la analítica
            "error_L2": np.sqrt(_squared_norm(x, psi_numerica - psi_analitica)),
        }
    )

    print(f"\nAnálisis durante la simulación:\n{df_analysis}")
    if PLOT_CONDITION:
        _plot_error(df_analysis, "t", "$t$", r"Error $L_2$ frente al tiempo", "errorL2_t.pdf")

    if not convergence_study:
        return (
            df_analysis,
            pd.DataFrame(columns=["Nx", "dx", "error_L2"]),
            pd.DataFrame(columns=["Nt", "dt", "error_L2"]),
        )

    # Unpacking de parámetros
    grid, packet = params.grid, params.wave_packet
    xmin, xmax, tf = grid.xmin, grid.xmax, grid.tf
    positions = resolve_packet_positions(packet.x0, packet.x0_positions, packet.n_packets)
    k0, sigma = packet.k0, packet.sigma

    # Usa los mismos parámetros de los paquetes para evaluar la solución analítica en cualquier malla.
    def analytical(x_grid: np.ndarray, time: float) -> np.ndarray:
        return wave_packet_superposition(x_grid, time, positions, k0, sigma)

    nx_base, nt_max = max(grid.nx, 800), max(grid.nt, 2000)

    ### ESTUDIO DE MALLA ESPACIAL ###
    # Varía los intervalos para que duplicar su número divida dx por dos.
    intervals = _resolutions(nx_base - 1, (0.125, 0.25, 0.5, 1.0, 2.0, 4.0))
    dx_min = (xmax - xmin) / intervals[-1]

    # Limita dt a dx_min / 25 para reducir la contribución temporal al error.
    dt_limit = dx_min / 25
    spatial_steps = max(nt_max - 1, ceil(tf / dt_limit))
    t_spatial = np.linspace(0, tf, spatial_steps + 1)
    dt_spatial = t_spatial[1] - t_spatial[0]
    spatial_rows = []
    for n_intervals in intervals:
        nx = n_intervals + 1
        x_grid = np.linspace(xmin, xmax, nx)
        psi0 = analytical(x_grid, 0)
        psi_numerica_final = crank_nicolson(
            x_grid, t_spatial, psi0, np.zeros_like(x_grid), final_only=True
        )
        psi_analitica_final = analytical(x_grid, tf)
        error = np.sqrt(_squared_norm(x_grid, psi_numerica_final - psi_analitica_final))
        spatial_rows.append((nx, x_grid[1] - x_grid[0], error))
    df_spatial = pd.DataFrame(spatial_rows, columns=["Nx", "dx", "error_L2"])

    ### ESTUDIO DE MALLA TEMPORAL ###
    # Malla espacial fija y referencia numérica con el doble de puntos temporales.
    x_grid = np.linspace(xmin, xmax, nx_base)
    psi0 = analytical(x_grid, 0)
    potential = np.zeros_like(x_grid)
    t_reference = np.linspace(0, tf, 2 * nt_max)
    psi_reference = crank_nicolson(x_grid, t_reference, psi0, potential, final_only=True)

    # Varía solo la malla temporal y compara cada estado final con la misma referencia.
    temporal_rows = []
    for nt in _resolutions(nt_max, (0.125, 0.25, 0.5, 0.75, 1.0)):
        t_grid = np.linspace(0, tf, nt)
        dt = t_grid[1] - t_grid[0]
        psi_numerica_final = crank_nicolson(x_grid, t_grid, psi0, potential, final_only=True)
        error = np.sqrt(_squared_norm(x_grid, psi_numerica_final - psi_reference))
        temporal_rows.append((nt, dt, error))
    df_temporal = pd.DataFrame(temporal_rows, columns=["Nt", "dt", "error_L2"])

    # Ajusta el orden espacial sobre las cuatro mallas más finas.
    finest = df_spatial.tail(4)
    spatial_order, spatial_intercept = _convergence_fit(finest, "dx")
    temporal_order, _ = _convergence_fit(df_temporal, "dt")

    # Muestra las tablas y los órdenes de convergencia estimados.
    print(f"\nConvergencia espacial (dt = {dt_spatial:.6g}):\n{df_spatial}")
    print(f"Orden espacial aproximado: {spatial_order:.2f} (cuatro mallas más finas)")
    print(f"\nConvergencia temporal:\n{df_temporal}")
    print(f"Orden temporal aproximado: {temporal_order:.2f}")

    # Guarda las dos curvas de convergencia si se solicitan gráficos.
    if PLOT_CONDITION:
        fit_curve = None
        if np.isfinite(spatial_order):
            dx_fit = finest["dx"].to_numpy()
            error_fit = np.exp(spatial_intercept + spatial_order * np.log(dx_fit))
            fit_curve = (dx_fit, error_fit)
        _plot_error(
            df_spatial, "dx", r"$\Delta x$",
            rf"Convergencia espacial ($p \approx {spatial_order:.2f}$)",
            "convergenciaespacial.pdf", logarithmic=True, fit_curve=fit_curve,
        )
        _plot_error(
            df_temporal, "dt", r"$\Delta t$",
            rf"Convergencia temporal ($p \approx {temporal_order:.2f}$)",
            "convergenciatemporal.pdf", logarithmic=True,
        )

    return df_analysis, df_spatial, df_temporal

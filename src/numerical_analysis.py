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


def _resolutions(max_points: int, factors: tuple[float, ...]) -> list[int]:
    """ Devuelve resoluciones únicas en orden ascendente.

    Multiplica `max_points` por cada factor, redondea el resultado y aplica
    un mínimo de 100 puntos por resolución.
    """
    # Siendo factors una lista de floats:
    return sorted({max(100, round(max_points * factor)) for factor in factors})


def _crank_nicolson_final(x: np.ndarray, t: np.ndarray, psi0: np.ndarray) -> np.ndarray:
    """Evoluciona ``psi0`` con potencial nulo y devuelve el último estado."""
    # La copia permite conservar esa fila sin retener toda la evolución.
    return crank_nicolson(x, t, psi0, np.zeros_like(x))[-1].copy()


def _convergence_order(df: pd.DataFrame, column: str) -> float:
    """ Estima el orden de convergencia con un ajuste lineal de log(error_L2)
    frente a log del paso (columna `column`, p. ej., `dx` o `dt`).

    Devuelve la pendiente usando solo pares finitos y positivos, o NaN si
    hay menos de dos.
    """
    # Conversión a arrays de numpy
    step = df[column].to_numpy()
    error = df["error_L2"].to_numpy()
    # Verificaciones de step y error
    valid = np.isfinite(step) & np.isfinite(error) & (step > 0) & (error > 0)
    if np.count_nonzero(valid) < 2: # si se cumple al menos una devuelve NaN
        return np.nan
    # Usamos np.polyfit(, 1) sobre dos arrays con transformación logarítmica
    # para obtener la regresión lineal correspondiente. Nos interesa únicamente
    # la pendiente (argumento [0]).
    return float(np.polyfit(np.log(step[valid]), np.log(error[valid]), 1)[0])


def _plot_error(
    df: pd.DataFrame,
    column: str,
    xlabel: str,
    title: str,
    filename: str,
    *,  # indica que necesariamente los siguientes parámetros han de ser pasados por nombre
    logarithmic: bool = False,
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
    """
    fig, ax = plt.subplots()
    if logarithmic:
        # Cada cuadrado representa una resolución de malla.
        ax.loglog(
            df[column], df["error_L2"], linestyle="None", marker="s",
            markerfacecolor="white", markeredgecolor="black",
        )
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Devuelve error y norma por instante y las tablas de convergencia.

    Las soluciones de entrada tienen forma ``(nt, nx)``. Las tablas de
    convergencia recogen el error final al refinar la malla espacial o temporal.
    Con ``PLOT_CONDITION=True`` se guardan las tres figuras en PDF.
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

    # Unpacking de parámetros
    grid, packet = params.grid, params.wave_packet
    xmin, xmax, tf = grid.xmin, grid.xmax, grid.tf
    positions = resolve_packet_positions(packet.x0, packet.x0_positions, packet.n_packets)
    k0, sigma = packet.k0, packet.sigma

    # Usa los mismos parámetros de los paquetes para evaluar la solución analítica en cualquier malla.
    def analytical(x_grid: np.ndarray, time: float) -> np.ndarray:
        return wave_packet_superposition(x_grid, time, positions, k0, sigma)

    # Fija las resoluciones máximas del estudio en al menos 800 puntos espaciales y 2000 temporales.
    nx_max, nt_max = max(grid.nx, 800), max(grid.nt, 2000)

    ### ESTUDIO DE MALLA ESPACIAL ###
    # Paso temporal fijo y referencia analítica en cada malla espacial.
    t_spatial = np.linspace(0, tf, nt_max)
    spatial_rows = []
    for nx in _resolutions(nx_max, (0.125, 0.25, 0.5, 1.0)):
        x_grid = np.linspace(xmin, xmax, nx)
        psi0 = analytical(x_grid, 0)
        psi_numerica_final = _crank_nicolson_final(x_grid, t_spatial, psi0)
        psi_analitica_final = analytical(x_grid, tf)
        error = np.sqrt(_squared_norm(x_grid, psi_numerica_final - psi_analitica_final))
        spatial_rows.append((nx, x_grid[1] - x_grid[0], error))
    df_spatial = pd.DataFrame(spatial_rows, columns=["Nx", "dx", "error_L2"])

    ### ESTUDIO DE MALLA TEMPORAL ###
    # Malla espacial fija y referencia numérica con el doble de puntos temporales.
    x_grid = np.linspace(xmin, xmax, nx_max)
    psi0 = analytical(x_grid, 0)
    t_reference = np.linspace(0, tf, 2 * nt_max)
    psi_reference = _crank_nicolson_final(x_grid, t_reference, psi0)

    # Varía solo la malla temporal y compara cada estado final con la misma referencia.
    temporal_rows = []
    for nt in _resolutions(nt_max, (0.125, 0.25, 0.5, 0.75, 1.0)):
        t_grid = np.linspace(0, tf, nt)
        psi_numerica_final = _crank_nicolson_final(x_grid, t_grid, psi0)
        error = np.sqrt(_squared_norm(x_grid, psi_numerica_final - psi_reference))
        temporal_rows.append((nt, t_grid[1] - t_grid[0], error))
    df_temporal = pd.DataFrame(temporal_rows, columns=["Nt", "dt", "error_L2"])

    # Estima cada orden como la pendiente del ajuste de log(error) frente a log(dx) o log(dt).
    spatial_order = _convergence_order(df_spatial, "dx")
    temporal_order = _convergence_order(df_temporal, "dt")

    # Muestra las tres tablas y los órdenes de convergencia estimados.
    print(f"\nAnálisis durante la simulación:\n{df_analysis}")
    print(f"\nConvergencia espacial:\n{df_spatial}")
    print(f"Orden espacial aproximado: {spatial_order:.2f}")
    print(f"\nConvergencia temporal:\n{df_temporal}")
    print(f"Orden temporal aproximado: {temporal_order:.2f}")

    # Si se solicitan gráficos, guarda el error por instante y las dos curvas de convergencia en PDF.
    if PLOT_CONDITION:
        _plot_error(df_analysis, "t", "$t$", r"Error $L_2$ frente al tiempo", "errorL2_t.pdf")
        _plot_error(
            df_spatial, "dx", r"$\Delta x$",
            rf"Convergencia espacial ($p \approx {spatial_order:.2f}$)",
            "convergenciaespacial.pdf", logarithmic=True,
        )
        _plot_error(
            df_temporal, "dt", r"$\Delta t$",
            rf"Convergencia temporal ($p \approx {temporal_order:.2f}$)",
            "convergenciatemporal.pdf", logarithmic=True,
        )

    return df_analysis, df_spatial, df_temporal

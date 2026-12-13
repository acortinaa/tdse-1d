from output_paths import output_file

from collections.abc import Sequence

import numpy as np
import matplotlib.pyplot as plt
import scienceplots

FILENAMES = {
    "sigma_comparison": "comparativesigmavalues.pdf",
    "reflection_transmission": "reflection_transmission.pdf",
    "barrier_height_sweep": "barrido_altura_barrera.pdf",
    "barrier_width_sweep": "barrido_anchura_barrera.pdf",
}

STUDY_NAMES = {
    "free": "Partícula libre",
    "barrier": "Barrera de potencial",
    "lattice": "Red de barreras",
    "dirac": "Potencial de Dirac",
}

SPACE_TIME_FILENAMES = {
    "free": "particula_libre_ev_temporal.pdf",
    "barrier": "barrera_de_potencial_ev_temporal.pdf",
    "lattice": "red_de_barreras_ev_temporal.pdf",
    "dirac": "potencial_de_dirac_ev_temporal.pdf",
}

plt.style.use(["science", "ieee"])

plt.rcParams.update(
    {
        "font.size": 8,
        "lines.markersize": 2.7,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "figure.figsize": (3.5, 2.2),
    }
)


def _save_figure(
    fig,
    filename: str,
    dpi: int = 300,
) -> None:
    """Guarda la figura en filename dentro del directorio de la ejecución."""

    filepath = output_file(filename)

    fig.savefig(
        filepath,
        dpi=dpi,
        bbox_inches="tight",
    )

    print(f"\nGráfico generado en {filepath}")


def plot_comparative_sigma_values(
    t: np.ndarray,
    sigma_x: np.ndarray,
    sigma_x_analytical: np.ndarray,
) -> None:

    fig, ax = plt.subplots()

    ax.plot(t, sigma_x, "d", label=r"$\sigma_x(t)$", lw=0.5)

    ax.plot(
        t,
        sigma_x_analytical,
        "--",
        label="Analítica",
    )

    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$\sigma_x$")
    ax.legend()

    fig.tight_layout()

    _save_figure(
        fig,
        FILENAMES["sigma_comparison"],
    )

    plt.close(fig)


def plot_space_time(
    x: np.ndarray,
    t: np.ndarray,
    probability: np.ndarray,
    x1_list: Sequence[float],
    x2_list: Sequence[float],
    study_case: str,
) -> None:

    if study_case not in STUDY_NAMES:
        raise ValueError(
            f"Caso de estudio desconocido: {study_case!r}. "
            f"Opciones disponibles: {list(STUDY_NAMES)}"
        )

    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.0))

    # Reducimos la resolución únicamente para la representación gráfica
    x_plot = x[::2]
    t_plot = t[::10]
    probability_plot = probability[::10, ::2]

    im = axs[0].imshow(
        probability_plot,
        extent=[
            x_plot[0],
            x_plot[-1],
            t_plot[0],
            t_plot[-1],
        ],
        origin="lower",
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
    )

    for x1, x2 in zip(x1_list, x2_list):
        axs[0].axvspan(
            x1,
            x2,
            alpha=0.35,
            color="white",
            linewidth=0,
        )

    axs[0].set_xlabel("$x$")
    axs[0].set_ylabel("$t$")
    axs[0].set_title(r"Densidad de probabilidad")

    fig.colorbar(
        im,
        ax=axs[0],
        label=r"$|\psi(x,t)|^2$",
    )

    # Representamos la misma evolución mediante curvas de nivel
    levels = np.linspace(
        probability_plot.min(),
        probability_plot.max(),
        12,
    )

    axs[1].contour(
        x_plot,
        t_plot,
        probability_plot,
        levels=levels,
        cmap="magma",
        linewidths=0.7,
    )

    for x1, x2 in zip(x1_list, x2_list):
        if x1 == x2:
            axs[1].axvline(x1, color="gray", alpha=0.5)
        else:
            axs[1].axvspan(x1, x2, alpha=0.25, color="gray", linewidth=0)

    axs[1].set_xlabel("$x$")
    axs[1].set_ylabel("$t$")
    axs[1].set_title("Curvas de nivel")

    fig.suptitle(STUDY_NAMES[study_case])

    fig.tight_layout()

    _save_figure(
        fig,
        SPACE_TIME_FILENAMES[study_case],
    )

    plt.close(fig)


def _plot_populations(ax, samples, left, right, region, *, markers=False):
    lines = ax.plot(samples, left, "o-" if markers else "-", label="Izquierda")
    lines += ax.plot(samples, right, "s-" if markers else "-", label="Derecha")
    if region is not None:
        lines += ax.plot(samples, region, "^-" if markers else "-", label="Región de interacción")
    ax.set_ylabel("Probabilidad")
    return lines


def _plot_balance(ax, samples, left, right, region, total):
    if region is None:
        ax.plot(samples, left + right, "--", label="Suma exterior")
    else:
        ax.plot(samples, left + region + right, "--", label="Suma de poblaciones")
    if total is not None:
        ax.plot(samples, total, ":", label="Norma total")
    ax.set_ylabel("Probabilidad")


def plot_reflection_transmission(
    t: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    *,
    P_region: np.ndarray | None = None,
    P_total: np.ndarray | None = None,
) -> None:
    """Representa poblaciones espaciales. R y T son los argumentos históricos."""
    fig, ax = plt.subplots(figsize=(5.2, 2.65), layout="constrained")
    _plot_populations(ax, t, R, T, P_region)
    _plot_balance(ax, t, R, T, P_region, P_total)
    ax.set_xlabel("$t$")
    fig.suptitle("Poblaciones espaciales")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)

    _save_figure(fig, FILENAMES["reflection_transmission"])
    plt.close(fig)


def _plot_barrier_sweep(samples, left, right, region, total, xlabel, filename, *,
                        E0=None, V0=None):
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.8))
    _plot_populations(axs[0], samples, left, right, region, markers=True)
    if E0 is not None:
        axs[0].axvline(E0, linestyle=":", color="gray", label=r"$k_0^2/2$")
    axs[0].set_title("Poblaciones finales" if V0 is None else rf"Poblaciones finales ($V_0={V0:.2f}$)")

    balance = axs[1]
    if region is not None and total is not None:
        residual = left + region + right - total
        balance.plot(samples, residual, "o-")
        balance.axhline(0.0, linestyle="--", color="gray")
        span = 1.1 * max(np.max(np.abs(residual)), np.finfo(float).eps)
        balance.set_ylim(-span, span)
        balance.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useOffset=False)
        balance.set_ylabel("Suma menos norma total")
        balance.set_title("Diferencia del balance")
    else:
        _plot_balance(balance, samples, left, right, region, total)
        balance.axhline(1.0, linestyle="-.", color="gray", label="Unidad")
        balance.set_title("Balance de probabilidad")
        balance.legend()

    for ax in axs:
        ax.set_xlabel(xlabel)
    axs[0].legend()
    fig.tight_layout()
    _save_figure(fig, filename)
    plt.close(fig)


def plot_barrier_height_sweep(
    V0: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    E0: float,
    *,
    P_region: np.ndarray | None = None,
    P_total: np.ndarray | None = None,
) -> None:
    _plot_barrier_sweep(
        V0, R, T, P_region, P_total, r"$V_0$", FILENAMES["barrier_height_sweep"], E0=E0,
    )


def plot_barrier_width_sweep(
    widths: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    V0: float,
    *,
    P_region: np.ndarray | None = None,
    P_total: np.ndarray | None = None,
) -> None:
    _plot_barrier_sweep(
        widths, R, T, P_region, P_total, r"Anchura $a=x_2-x_1$",
        FILENAMES["barrier_width_sweep"], V0=V0,
    )

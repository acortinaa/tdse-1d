from pathlib import Path

from output_paths import get_run_directory

import numpy as np
import matplotlib.pyplot as plt
import scienceplots

FILENAMES = {
    "wave_packets": "wavepackets.pdf",
    "sigma_comparison": "comparativesigmavalues.pdf",
    "barrier": "barreradepotencial_unidimensional.pdf",
    "space_time": "barreradepotencial_unidimensional_ev_temporal.pdf",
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
) -> Path:

    filepath = get_run_directory() / filename

    fig.savefig(
        filepath,
        dpi=dpi,
        bbox_inches="tight",
    )

    print(f"\nGráfico generado en {filepath}")

    return filepath


def plot_wave_packets(
    x: np.ndarray,
    t: np.ndarray,
    prob_psi: np.ndarray,
) -> None:

    fig, ax = plt.subplots()

    for i, ti in enumerate(t):
        ax.plot(
            x,
            prob_psi[i],
            label=f"$t={ti:.2f}$",
        )

    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$|\psi(x,t)|^2$")
    ax.legend()

    fig.tight_layout()

    _save_figure(
        fig,
        FILENAMES["wave_packets"],
    )

    plt.close(fig)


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


def plot_barrier(
    x: np.ndarray,
    probability: np.ndarray,
    V: np.ndarray,
    tf: float,
) -> None:

    fig, ax = plt.subplots()

    ax.plot(
        x,
        probability[0],
        label=r"$|\psi(x,0)|^2$",
    )

    ax.plot(
        x,
        probability[-1],
        label=rf"$|\psi(x,t_f)|^2$",
    )

    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$|\psi(x,t)|^2$")

    ax2 = ax.twinx()

    ax2.plot(
        x,
        V,
        "--",
        label=r"$V(x)$",
    )

    ax2.set_ylabel(r"$V(x)$")

    ax2.text(
        0.05,
        0.9,
        rf"$t_f={tf:.2f}$",
        bbox=dict(
            fc="white",
            ec="black",
            boxstyle="square",
        ),
        transform=ax2.transAxes,
    )

    # Unificamos las leyendas de ambos ejes
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax.legend(
        lines + lines2,
        labels + labels2,
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="black",
        framealpha=1.0,
        fancybox=False,
        shadow=False,
        bbox_to_anchor=(0.5, 1.18),
    )

    fig.tight_layout()
    filename = FILENAMES["barrier"]

    _save_figure(
        fig,
        FILENAMES["barrier"],
    )

    plt.close(fig)


def plot_space_time(
    x: np.ndarray,
    t: np.ndarray,
    probability: np.ndarray,
    x1_list: list[float],
    x2_list: list[float],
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
        axs[1].axvspan(
            x1,
            x2,
            alpha=0.25,
            color="gray",
            linewidth=0,
        )

    axs[1].set_xlabel("$x$")
    axs[1].set_ylabel("$t$")
    axs[1].set_title("Curvas de nivel")

    fig.suptitle(STUDY_NAMES[study_case])

    fig.tight_layout()

    filename = SPACE_TIME_FILENAMES[study_case]

    _save_figure(
        fig,
        SPACE_TIME_FILENAMES[study_case],
    )

    plt.close(fig)


def plot_reflection_transmission(
    t: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
) -> None:

    fig, ax = plt.subplots()

    ax.plot(
        t,
        R,
        label="$R(t)$",
    )

    ax.plot(
        t,
        T,
        label="$T(t)$",
    )

    ax.plot(
        t,
        R + T,
        "--",
        label="$R(t)+T(t)$",
    )

    ax.set_xlabel("$t$")
    ax.set_ylabel("Probabilidad")
    ax.legend()

    fig.tight_layout()
    filename = FILENAMES["reflection_transmission"]

    _save_figure(
        fig,
        FILENAMES["reflection_transmission"],
    )

    plt.close(fig)


def plot_barrier_height_sweep(
    V0: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    E0: float,
) -> None:

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(7.16, 2.8),
    )

    # Reflexión y transmisión frente a la altura
    axs[0].plot(
        V0,
        R,
        "o-",
        label="$R$",
    )

    axs[0].plot(
        V0,
        T,
        "s-",
        label="$T$",
    )

    axs[0].axvline(
        E0,
        linestyle=":",
        color="gray",
        label=r"$E_0$",
    )

    axs[0].set_xlabel(r"$V_0$")
    axs[0].set_ylabel("Probabilidad")
    axs[0].set_title("Reflexión y transmisión")
    axs[0].legend()

    # Comprobación del balance de probabilidad
    axs[1].plot(
        V0,
        R + T,
        "o-",
        label="$R+T$",
    )

    axs[1].axhline(
        1.0,
        linestyle="--",
        color="gray",
        label="Unidad",
    )

    axs[1].set_xlabel(r"$V_0$")
    axs[1].set_ylabel("Probabilidad")
    axs[1].set_title("Balance de probabilidad")
    axs[1].legend()

    fig.tight_layout()

    _save_figure(
        fig,
        FILENAMES["barrier_height_sweep"],
    )

    plt.close(fig)


def plot_barrier_width_sweep(
    widths: np.ndarray,
    R: np.ndarray,
    T: np.ndarray,
    V0: float,
) -> None:

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(7.16, 2.8),
    )

    # Reflexión y transmisión frente a la anchura
    axs[0].plot(
        widths,
        R,
        "o-",
        label="$R$",
    )

    axs[0].plot(
        widths,
        T,
        "s-",
        label="$T$",
    )

    axs[0].set_xlabel(r"Anchura $a=x_2-x_1$")
    axs[0].set_ylabel("Probabilidad")
    axs[0].set_title(rf"$V_0={V0:.2f}$")
    axs[0].legend()

    # Comprobación del balance de probabilidad
    axs[1].plot(
        widths,
        R + T,
        "o-",
        label="$R+T$",
    )

    axs[1].axhline(
        1.0,
        linestyle="--",
        color="gray",
        label="Unidad",
    )

    axs[1].set_xlabel(r"Anchura $a=x_2-x_1$")
    axs[1].set_ylabel("Probabilidad")
    axs[1].set_title("Balance de probabilidad")
    axs[1].legend()

    fig.tight_layout()

    _save_figure(
        fig,
        FILENAMES["barrier_width_sweep"],
    )

    plt.close(fig)


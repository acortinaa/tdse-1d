from pathlib import Path
from time import perf_counter
from datetime import datetime

from output_paths import get_run_directory

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def _format_duration(seconds: float) -> str:
    """Devuelve una duración legible en formato mm:ss o hh:mm:ss."""
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def animate_time_evolution(
    results: dict,
    case_name: str,
    output_path: str | Path | None = None,
    max_frames: int = 60,
    fps: int = 12,
    dpi: int = 300,
    progress_step: int = 5,
) -> None:
    """Genera un GIF de la evolución temporal de una simulación.

    El progreso y el tiempo de generación se muestran en terminal y se guardan en un archivo .log.

    Parameters
    ----------
    results : dict
        Diccionario devuelto por run_barrier_study() o
        run_barrier_lattice_study().
    case_name : str
        Identificador del caso: "barrier" o "lattice".
    output_path : str | Path | None
        Ruta de salida. Se usa extensión .gif.
    max_frames : int
        Número máximo de fotogramas. Menos fotogramas generan más rápido.
    fps : int
        Fotogramas por segundo del GIF.
    dpi : int
        Resolución de renderizado. Con figsize=(10, 6), dpi=100 genera
        una imagen de aproximadamente 1000 x 600 píxeles.
    progress_step : int
        Frecuencia de actualización del progreso, expresada en porcentaje.
    """
    # Nombre del archivo según el tipo de estudio
    filenames = {
        "barrier": "barrera_animacion.gif",
        "lattice": "red_barreras_animacion.gif",
    }

    # Si no se especifica una ruta, utilizar el directorio de esta ejecución
    if output_path is None:
        output_path = get_run_directory() / filenames.get(
            case_name, f"{case_name}_animacion.gif"
        )
    else:
        output_path = Path(output_path)

    # Asegurar que existe el directorio de destino
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Comprobamos que disponemos de los datos necesarios
    required = ("x", "t", "V", "probability", "R_t", "T_t", "x1", "x2")
    missing = [key for key in required if key not in results]    # lista de datos faltantes
    if missing:
        raise KeyError(f"Faltan resultados necesarios para la animación: {missing}")

    # Recuperamos los resultados de la simulación
    x = np.asarray(results["x"])
    t = np.asarray(results["t"])
    V = np.asarray(results["V"])
    probability = np.asarray(results["probability"])
    R = np.asarray(results["R_t"])
    T = np.asarray(results["T_t"])
    x1 = float(results["x1"])
    x2 = float(results["x2"])

    # Comprobaciones básicas antes de animar
    if probability.shape != (len(t), len(x)):
        raise ValueError("La forma de probability debe ser (len(t), len(x)).")
    if V.shape != x.shape:
        raise ValueError("El potencial V debe tener la misma forma que x.")
    if R.size != t.size or T.size != t.size:
        raise ValueError("R_t y T_t deben tener tantos elementos como t.")
    if len(x) < 2 or len(t) < 2:
        raise ValueError("Se necesitan al menos dos puntos en cada eje.")
    if max_frames < 2 or fps < 1 or dpi < 40:
        raise ValueError("Usa max_frames >= 2, fps >= 1 y dpi >= 40.")
    if progress_step < 1 or progress_step > 100:
        raise ValueError("progress_step debe estar entre 1 y 100.")

    # Garantizamos la extensión GIF
    if output_path.suffix.lower() != ".gif":
        output_path = output_path.with_suffix(".gif")   # añadimos extensión .gif

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_path.with_suffix(".log")

    # Elegimos los instantes que se renderizarán
    frames = np.unique(np.linspace(0, len(t) - 1, min(max_frames, len(t)), dtype=int))    # garantizamos orden y unicidad en el array de frames
    total_frames = len(frames)

    # Reducimos la resolución de las curvas exclusivamente para visualizar
    profile_step = max(1, len(x) // 2500)   # cota máxima
    x_profile = x[::profile_step]
    V_profile = V[::profile_step]
    probability_profile = probability[:, ::profile_step]

    # Reducimos la resolución del mapa espacio-temporal
    x_indices = np.unique(np.linspace(0, len(x) - 1, min(600, len(x)), dtype=int))
    t_indices = np.unique(np.linspace(0, len(t) - 1, min(400, len(t)), dtype=int))
    x_map = x[x_indices]
    t_map = t[t_indices]

    probability_map = probability[np.ix_(t_indices, x_indices)] # Toma N 1-D secuencias y devuelve N salidas con N dimensiones cada una, conformando un map.

    # DOC. -> This function takes N 1-D sequences and returns N outputs with N dimensions each, such that the shape is 1 in all but one dimension and the dimension with the non-unit shape value cycles through all N dimensions.

    # Probabilidad en la región entre los límites exteriores del estudio
    region_mask = (x >= x1) & (x <= x2)
    if np.count_nonzero(region_mask) < 2:
        raise ValueError("La región de dispersión contiene menos de dos puntos.")
    P_region = np.trapezoid(probability[:, region_mask], x[region_mask], axis=1) # calculamos la probabilidad en la región

    # Figura compuesta
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    ax_profile = axs[0, 0]
    ax_spacetime = axs[0, 1]
    ax_reflection = axs[1, 0]
    ax_region = axs[1, 1]

    fig.suptitle(
        {"barrier": "Barrera de potencial", "lattice": "Red de barreras"}.get(
            case_name, case_name
        ),
        fontsize=12,
    )

    # 1. Densidad de probabilidad y potencial
    (line_density,) = ax_profile.plot(
        x_profile, probability_profile[0], label=r"$|\psi(x,t)|^2$"
    )
    ax_profile.set_xlabel("$x$")
    ax_profile.set_ylabel(r"$|\psi(x,t)|^2$")
    ax_profile.set_xlim(x[0], x[-1])
    ax_profile.set_ylim(0, max(1.05 * float(np.max(probability)), 1e-8))

    ax_potential = ax_profile.twinx()
    (line_potential,) = ax_potential.plot(
        x_profile, V_profile, "--", color="black", alpha=0.75, label="$V(x)$"
    )
    ax_potential.set_ylabel("$V(x)$")
    ax_potential.set_ylim(min(0.0, float(np.min(V))), max(1.0, float(np.max(V)) * 1.1))
    ax_profile.legend(
        [line_density, line_potential],
        [line_density.get_label(), line_potential.get_label()],
        loc="upper right",
        fontsize=8,
    )
    time_text = ax_profile.text(
        0.03,
        0.92,
        "",
        transform=ax_profile.transAxes,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
    )

    # 2. Mapa espacio-temporal: negro al inicio, trayectoria revelada progresivamente
    cmap = plt.get_cmap("magma").copy()
    cmap.set_under("black")
    vmax = max(float(np.max(probability_map)), 1e-12)
    vmin = vmax * 1e-3
    visible_map = np.zeros_like(probability_map, dtype=float)
    image = ax_spacetime.imshow(
        visible_map,
        extent=[x_map[0], x_map[-1], t_map[0], t_map[-1]],
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax_spacetime.set_xlim(x_map[0], x_map[-1])
    ax_spacetime.set_ylim(t_map[0], t_map[-1])
    ax_spacetime.set_xlabel("$x$")
    ax_spacetime.set_ylabel("$t$")
    ax_spacetime.set_title("Trayectoria espacio-temporal")
    fig.colorbar(image, ax=ax_spacetime, label=r"$|\psi(x,t)|^2$")

    # Marcamos las posiciones de todas las barreras usando el potencial
    active = V > 0
    transitions = np.diff(np.r_[False, active, False].astype(int))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1) - 1
    for start, end in zip(starts, ends):
        ax_spacetime.axvline(
            x[start], color="cyan", linestyle=":", linewidth=0.8, alpha=0.7
        )
        ax_spacetime.axvline(
            x[end], color="cyan", linestyle=":", linewidth=0.8, alpha=0.7
        )

    map_time_text = ax_spacetime.text(
        0.03,
        0.94,
        "",
        color="white",
        transform=ax_spacetime.transAxes,
        bbox={"facecolor": "black", "alpha": 0.75, "edgecolor": "none"},
    )

    # 3. Reflexión y transmisión
    (line_R,) = ax_reflection.plot([], [], label="$R(t)$")
    (line_T,) = ax_reflection.plot([], [], label="$T(t)$")
    (line_R_plus_T,) = ax_reflection.plot([], [], "--", label="$R(t)+T(t)$")
    ax_reflection.set_xlabel("$t$")
    ax_reflection.set_ylabel("Probabilidad")
    ax_reflection.set_xlim(t[0], t[-1])
    ax_reflection.set_ylim(0, 1.05)
    ax_reflection.legend(fontsize=8)
    ax_reflection.set_title("Reflexión y transmisión")

    # 4. Probabilidad en la región de dispersión
    (line_region,) = ax_region.plot([], [], label=r"$P_{\mathrm{region}}(t)$")
    (line_balance,) = ax_region.plot(
        [], [], "--", label=r"$R(t)+T(t)+P_{\mathrm{region}}(t)$"
    )
    ax_region.axhline(1.0, linestyle=":", color="black", alpha=0.7, label="Unidad")
    ax_region.set_xlim(t[0], t[-1])
    ax_region.set_ylim(0, 1.05)
    ax_region.set_xlabel("$t$")
    ax_region.set_ylabel("Probabilidad")
    ax_region.legend(fontsize=7)
    ax_region.set_title("Balance de probabilidad")

    fig.tight_layout(rect=(0, 0, 1, 0.95))

    # Actualiza cada fotograma
    def update(frame: int):
        current_time = float(t[frame])
        line_density.set_ydata(probability_profile[frame])
        time_text.set_text(rf"$t={current_time:.3f}$")
        map_time_text.set_text(rf"$t={current_time:.3f}$")

        n_visible = np.searchsorted(t_map, current_time, side="right")
        n_visible = max(1, min(n_visible, len(t_map)))
        visible_map.fill(0.0)
        visible_map[:n_visible, :] = probability_map[:n_visible, :]
        image.set_data(visible_map)

        line_R.set_data(t[: frame + 1], R[: frame + 1])
        line_T.set_data(t[: frame + 1], T[: frame + 1])
        line_R_plus_T.set_data(t[: frame + 1], R[: frame + 1] + T[: frame + 1])
        line_region.set_data(t[: frame + 1], P_region[: frame + 1])
        line_balance.set_data(
            t[: frame + 1],
            R[: frame + 1] + T[: frame + 1] + P_region[: frame + 1],
        )

        return (
            line_density,
            time_text,
            map_time_text,
            image,
            line_R,
            line_T,
            line_R_plus_T,
            line_region,
            line_balance,
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=1000 / fps,
        blit=False,
        repeat=False,
        cache_frame_data=False,
    )

    # Control de tiempo, progreso en terminal y registro persistente
    start_time = perf_counter()
    last_reported_percent = -progress_step

    # np.ceil:  redondea cada número hacia arriba hasta el entero más pequeño
    # que sea mayor o igual que dicho valor.
    progress_interval = max(1, int(np.ceil(total_frames * progress_step / 100)))

    def report_progress(current_frame, total):
        nonlocal last_reported_percent
        completed = min(int(current_frame) + 1, total_frames)
        percent = int(100 * completed / total_frames)
        should_report = (
            completed == 1
            or completed == total_frames
            or completed % progress_interval == 0
            or percent >= last_reported_percent + progress_step
        )
        if not should_report:
            return

        elapsed = perf_counter() - start_time
        eta = elapsed * (total_frames - completed) / completed
        message = (
            f"Animación: {completed:>3}/{total_frames} fotogramas "
            f"({percent:>3} %) | transcurrido {_format_duration(elapsed)} "
            f"| restante aprox. {_format_duration(eta)}"
        )
        print("\r" + message, end="\n" if completed == total_frames else "", flush=True)
        log_file.write(message + "\n")
        log_file.flush()
        last_reported_percent = percent

    start_stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    log_header = (
        f"Inicio: {start_stamp}\n"
        f"Caso: {case_name}\n"
        f"Salida: {output_path}\n"
        f"Fotogramas: {total_frames}\n"
        f"FPS: {fps}\n"
        f"Resolución aproximada: {10 * dpi} x {6 * dpi} px\n"
        "--- Progreso ---\n"
    )

    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            log_file.write(log_header)
            log_file.flush()
            animation.save(
                output_path,
                writer=PillowWriter(fps=fps),
                dpi=dpi,
                progress_callback=report_progress,
            )
            elapsed_total = perf_counter() - start_time
            final_message = (
                f"Tiempo total de generación: {_format_duration(elapsed_total)} "
                f"({elapsed_total:.2f} s)\n"
                f"Tamaño del GIF: {output_path.stat().st_size / (1024 ** 2):.2f} MiB\n"
                f"Registro: {log_path}\n"
            )
            print(final_message)
            log_file.write(final_message)
            log_file.flush()
    except Exception as exc:
        elapsed_total = perf_counter() - start_time
        error_message = (
            f"ERROR durante la generación tras {_format_duration(elapsed_total)}: "
            f"{type(exc).__name__}: {exc}\n"
        )
        print(error_message)
        try:
            with log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(error_message)
        except OSError:
            pass
        plt.close(fig)
        raise

    plt.close(fig)
    print(f"GIF generado en {output_path}")

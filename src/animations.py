from output_paths import output_file
from analysis import spatial_populations
from plotting import _plot_populations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def animate_time_evolution(
    results: dict,
    case_name: str,
    output_path: str | None = None,
    max_frames: int = 60,
    fps: int = 12,
    dpi: int = 300,
) -> None:
    """ Anima el perfil, el mapa espacio-temporal y las poblaciones.

    Si no se indica output_path, el GIF se guarda en el directorio de la
    ejecución con un nombre según case_name. Si la ruta no acaba en .gif,
    se añade la extensión automáticamente.
    """
    # Nombre del archivo según el tipo de estudio
    filenames = {
        "barrier": "barrera_animacion.gif",
        "lattice": "red_barreras_animacion.gif",
    }

    # Si no se especifica una ruta, utilizar el directorio de esta ejecución
    if output_path is None:
        # Obtener el caso específico a partir del diccionario de filenames
        output_path = filenames.get(case_name, f"{case_name}_animacion.gif")
    else:
        output_path = str(output_path)

    # Garantizamos la extensión GIF
    if not output_path.lower().endswith(".gif"):
        output_path = f"{output_path}.gif"

    # Garantizamos que se guarde correctamente en la carpeta contenedora de resultados
    output_path = output_file(output_path)  # de output_paths.py

    # Comprobamos que disponemos de los datos necesarios
    required = ("x", "t", "V", "probability", "x1", "x2")
    missing = [
        key for key in required if key not in results
    ]  # lista de datos faltantes
    if missing:
        raise KeyError(f"Faltan resultados necesarios para la animación: {missing}")

    # Recuperamos los resultados de la simulación
    x = np.asarray(results["x"])
    t = np.asarray(results["t"])
    V = np.asarray(results["V"])
    probability = np.asarray(results["probability"])
    x1 = float(results["x1"])
    x2 = float(results["x2"])

    # Comprobaciones básicas antes de animar
    if len(x) < 2 or len(t) < 2:
        raise ValueError("Se necesitan al menos dos puntos en cada eje.")
    if max_frames < 2 or fps < 1 or dpi < 40:
        raise ValueError("Usa max_frames >= 2, fps >= 1 y dpi >= 40.")

    # Elegimos los instantes que se renderizarán
    frames = np.unique(
        np.linspace(0, len(t) - 1, min(max_frames, len(t)), dtype=int)
    )  # garantizamos orden y unicidad en el array de frames

    # Reducimos la resolución de las curvas exclusivamente para visualizar
    profile_step = max(1, len(x) // 2500)  # cota máxima
    x_profile = x[::profile_step]
    V_profile = V[::profile_step]
    probability_profile = probability[:, ::profile_step]

    # Reducimos la resolución del mapa espacio-temporal
    x_indices = np.unique(np.linspace(0, len(x) - 1, min(600, len(x)), dtype=int))
    t_indices = np.unique(np.linspace(0, len(t) - 1, min(400, len(t)), dtype=int))
    x_map = x[x_indices]
    t_map = t[t_indices]

    # Necesitamos construir el mapa para pasarselo a imshow() y hacer el mapa
    # espacio--temporal. Como tenemos una secuencia de indices unidimensionales,
    # creamos un mapa de N salidas con N dimensiones cada una.

    # Traducido viene a ser: de probability, toma las filas t_indices y, dentro
    # de cada una, las columnas x_indices
    probability_map = probability[
        np.ix_(t_indices, x_indices)
    ]  # Toma N 1-D secuencias y devuelve N salidas con N dimensiones cada una, conformando un map.

    # Reconstruimos las poblaciones desde la densidad si no vienen en los resultados.
    population_keys = ("P_left", "P_region", "P_right")
    if all(key in results for key in population_keys):   # si ya están en los resultados
        left, region, right = (np.asarray(results[key]) for key in population_keys)
    else:                                                # si no están en los resultados, se generan
        left, region, right = spatial_populations(x, probability, x1, x2)   # función de analysis.py

    # El panel de poblaciones ocupa las dos columnas de la segunda fila.
    fig = plt.figure(figsize=(10, 6))
    grid = fig.add_gridspec(2, 2)
    ax_profile = fig.add_subplot(grid[0, 0])
    ax_spacetime = fig.add_subplot(grid[0, 1])
    ax_populations = fig.add_subplot(grid[1, :])

    fig.suptitle(
        {"barrier": "Barrera de potencial", "lattice": "Red de barreras"}.get(
            case_name, case_name
        ),
        fontsize=12,
    )

    # 1. Densidad de probabilidad y potencial: AX_PROFILE
    (line_density,)= ax_profile.plot(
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
        [line_density, line_potential],  # por este motivo deben ser pasado cada elemento como tuplas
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

    # 2. Mapa espacio-temporal que se revela a medida que avanza la animación.
    # La paleta muestra en negro las densidades por debajo de vmin.
    cmap = plt.get_cmap("magma").copy()
    cmap.set_under("black")

    # El mapa completo fija una escala común para todos los fotogramas.
    # El límite inferior mantiene vmax positivo incluso con densidad nula.
    vmax = max(float(np.max(probability_map)), 1e-12)
    vmin = vmax * 1e-3  # Umbral de color del 0,1 % de vmax.

    # La imagen inicial tiene la forma del mapa completo y empieza en negro.
    # update revela sus filas hasta el tiempo del fotograma.
    visible_map = np.zeros_like(probability_map, dtype=float)
    image = ax_spacetime.imshow(
        visible_map,
        # Los bordes de la imagen se expresan en las coordenadas físicas x y t.
        extent=[x_map[0], x_map[-1], t_map[0], t_map[-1]],
        origin="lower",  # Coloca el primer instante en la parte inferior.
        aspect="auto",  # Ajusta la imagen al espacio del panel.
        interpolation="nearest",  # Dibuja las celdas sin suavizar los colores.
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax_spacetime.set_xlim(x_map[0], x_map[-1])
    ax_spacetime.set_ylim(t_map[0], t_map[-1])
    ax_spacetime.set_xlabel("$x$")
    ax_spacetime.set_ylabel("$t$")
    ax_spacetime.set_title("Trayectoria espacio-temporal")
    # La barra relaciona cada color con su densidad de probabilidad.
    fig.colorbar(image, ax=ax_spacetime, label=r"$|\psi(x,t)|^2$")

    # Usa los bordes de la simulación o búscalos en el potencial de la malla.
    intervals = results.get("intervals")  # results: dict
    if intervals is None:
        inside = V != 0  # condición de puntos interiores. V: np.ndarray
        # Para cada nodo, indica si su vecino está dentro de una barrera.
        # Fuera de la malla contamos el vecino como exterior.
        left_inside = np.concatenate(([False], inside[:-1]))
        right_inside = np.concatenate((inside[1:], [False]))

        # Un tramo empieza o termina donde hay potencial y el vecino queda fuera.
        starts = x[inside & ~left_inside]  # ~ invierte los valores True y False
        ends = x[inside & ~right_inside]   # ~ invierte los valores True y False
         # Empareja el primer inicio con el primer fin, el segundo inicio con el
         # segundo fin, y así sucesivamente.
        intervals = zip(starts, ends)

    for start, end in intervals:
        # Un tramo de un solo nodo se marca con una sola línea.
        edges = (start,) if start == end else (start, end)
        for edge in edges:
            ax_spacetime.axvline(edge, color="cyan", linestyle=":", linewidth=0.8, alpha=0.7)

    # Crea la etiqueta que update() rellenará con el tiempo de cada fotograma.
    map_time_text = ax_spacetime.text(
        0.03,  # 3 % del ancho del panel desde la izquierda.
        0.94,  # 94 % de la altura del panel desde abajo.
        "",  # Empieza sin texto.
        color="white",  # Color de las letras.
        transform=ax_spacetime.transAxes,  # Usa coordenadas relativas al panel, no valores de x y t.
        bbox={"facecolor": "black", "alpha": 0.75, "edgecolor": "none"},  # Fondo negro semitransparente sin borde.
    )

    # 3. Poblaciones espaciales: AX_POPULATIONS
    line_left, line_right, line_region = _plot_populations(
        ax_populations, t[:1], left[:1], right[:1], region[:1]
    )   # función ya predefinida en plotting.py
    ax_populations.set_xlabel("$t$")
    ax_populations.set_xlim(t[0], t[-1])
    ax_populations.set_ylim(0, 1.05)
    ax_populations.legend(fontsize=8, loc="upper center", ncol=3)
    ax_populations.set_title("Poblaciones espaciales")

    fig.tight_layout(rect=(0, 0, 1, 0.95))

    def update(frame: int) -> None:
        """Actualiza los tres paneles en el instante ``t[frame]``."""
        time_label = f"$t={t[frame]:.3f}$"  # tiempo actual

        # Estos métodos set_...() son propios de Matplotlib para actualizar algo
        # que ya está dibujado. Cada fotograma reutiliza la misma curva, el
        # mismo texto y la misma imagen. Como los hemos dibujado antes de
        # actualizar el gráfico, estos métodos servirán para actualizar dichos
        # valores en cada frame.

        line_density.set_ydata(probability_profile[frame])
        time_text.set_text(time_label)
        map_time_text.set_text(time_label)

        # Las filas del mapa que corresponden a tiempos futuros quedan a cero.
        visible_map[:] = probability_map
        visible_map[t_map > t[frame]] = 0
        image.set_data(visible_map)

        # Las curvas de población incluyen el inicio y el fotograma actual.
        shown_times = t[:frame + 1]
        line_left.set_data(shown_times, left[:frame + 1])
        line_right.set_data(shown_times, right[:frame + 1])
        line_region.set_data(shown_times, region[:frame + 1])

    animation = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=1000 / fps,
        blit=False,
        repeat=False,
        cache_frame_data=False,
    )

    def report_progress(current_frame: int, total_frames: int):
        """ Muestra por pantalla el progreso en la animación. """
        completed = current_frame + 1
        percent = int(100 * completed / total_frames)
        print(# :>3 reserva al menos tres caracteres y alinean el numero a la derecha
            f"\rAnimación: {completed:>3}/{total_frames} fotogramas ({percent:>3} %)",
            end="Animación finalizada" if completed == total_frames else "",
            flush=True,  # libera los anteriores de memoria
        )

    # Forma común de guardar una animación de FuncAnimation, con PillowWriter
    animation.save(
        output_path,
        writer=PillowWriter(fps=fps),
        dpi=dpi,
        progress_callback=report_progress,
    )

    plt.close(fig)
    print(f"GIF generado en {output_path}")

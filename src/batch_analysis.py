"""Ejecuta los siete casos y guarda sus comparativas en results/lote_<fecha>/."""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np

from output_paths import BASE_RESULTS_DIR
from plotting import _plot_balance, _plot_populations


# Todos los casos usan el mismo dominio, tiempo final y pasos dx y dt.
# Los números se escriben como texto porque se pasan por la línea de comandos.
GRID = ["--tf", "20", "--xmin", "-40", "--xmax", "40", "--dx", "0.05", "--dt", "0.01"]

# Cada caso tiene tres partes: nombre de la carpeta, título del panel y
# argumentos que recibe main.py. La primera opción indica el tipo de estudio.
CASES = (
    ("barrera_1paquete", "Barrera única, 1 paquete",
     ["barrier", "--packets", "1", "--x0", "-15", "--V0", "1", "--x1", "-1", "--x2", "1"]),
    ("barrera_2paquetes", "Barrera única, 2 paquetes",
     ["barrier", "--packets", "2", "--x0", "-15", "15", "--V0", "1", "--x1", "-1", "--x2", "1"]),
    ("barrera_alta", "Barrera alta, 1 paquete",
     ["barrier", "--packets", "1", "--x0", "-15", "--V0", "2", "--x1", "-2", "--x2", "2"]),
    ("red_3barreras", "Red de 3 barreras, 1 paquete",
     ["lattice", "--packets", "1", "--x0", "-15", "--V0", "1", "--x1", "-2", "--x2", "-1",
      "--n-barriers", "3", "--gap", "2"]),
    ("red_5barreras_2paquetes", "Red de 5 barreras, 2 paquetes",
     ["lattice", "--packets", "2", "--x0", "-15", "15", "--V0", "1", "--x1", "-3", "--x2", "-2",
      "--n-barriers", "5", "--gap", "1"]),
    ("dirac_1paquete", "Dirac, 1 paquete",
     ["dirac", "--packets", "1", "--x0", "-15", "--V0", "1", "--x1", "0"]),
    ("dirac_2paquetes", "Dirac, 2 paquetes",
     ["dirac", "--packets", "2", "--x0", "-15", "15", "--V0", "2", "--x1", "0"]),
)


def plot_comparison(batch_dir: Path) -> None:
    """Dibuja los mapas con la misma escala de color y las poblaciones con una leyenda común."""
    # Ocho paneles: siete para los casos y uno libre.
    maps_fig, maps_axes = plt.subplots(4, 2, figsize=(7.16, 7), layout="constrained")
    pops_fig, pops_axes = plt.subplots(4, 2, figsize=(7.16, 7), layout="constrained")
    maps = []

    # Recorremos cada uno de los casos (CASES)
    # zip empareja cada caso con su panel en las dos figuras.
    for map_ax, pop_ax, (name, title, _) in zip(maps_axes.flat, pops_axes.flat, CASES):
        # El .npz reúne los datos que guardó el simulador para este caso.
        with np.load(batch_dir / name / "resultados.npz") as data:
            t = data["t"]
            # La densidad tiene filas de tiempo y columnas de posición.
            # Dibujamos uno de cada diez tiempos y uno de cada dos puntos
            # espaciales para aligerar el mapa. El archivo conserva todos los datos.
            maps.append((data["x"][::2], t[::10], data["probability"][::10, ::2].copy()))

            # Las poblaciones y la norma ya están calculadas. Las dibujamos
            # para todos los tiempos, junto con la suma de las tres poblaciones.
            left, region, right, total = (
                data[key] for key in ("P_left", "P_region", "P_right", "P_total")
            )
            _plot_populations(pop_ax, t, left, right, region)
            _plot_balance(pop_ax, t, left, right, region, total)

        map_ax.set(title=title, xlabel="$x$", ylabel="$t$")
        pop_ax.set(title=title, xlabel="$t$", ylim=(-0.03, 1.05))

    # Esperamos a tener todos los mapas para usar la misma escala de color.
    # Así, un mismo color representa la misma densidad en los siete casos.
    levels = np.linspace(0, max(density.max() for _, _, density in maps), 25)
    for ax, (x, t, density) in zip(maps_axes.flat, maps):
        contour = ax.contourf(x, t, density, levels=levels, cmap="magma")

    # Una barra de color para los mapas y una leyenda común para las poblaciones.
    maps_axes.flat[-1].set_axis_off()
    maps_fig.colorbar(contour, ax=list(maps_axes.flat)[:-1], label=r"$|\psi(x,t)|^2$")
    pops_axes.flat[-1].set_axis_off()
    handles, labels = pops_axes.flat[0].get_legend_handles_labels()
    pops_axes.flat[-1].legend(handles, labels, loc="center")

    maps_fig.savefig(batch_dir / "comparacion_lote.pdf", bbox_inches="tight")
    pops_fig.savefig(batch_dir / "comparacion_poblaciones.pdf", bbox_inches="tight")
    plt.close(maps_fig)
    plt.close(pops_fig)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    # Buscamos main.py junto a este script para poder lanzar el lote desde otra carpeta.
    main_script = Path(__file__).resolve().with_name("main.py")
    batch_dir = BASE_RESULTS_DIR / datetime.now().strftime("lote_%Y%m%d_%H%M%S_%f")
    batch_dir.mkdir(parents=True)
    # flush obliga a mostrar o escribir el texto al instante, vaciando el búfer
    # de memoria en ese mismo momento. Como el mensaje de salida es largo, conviene.
    print(f"\nResultados del lote: {batch_dir}", flush=True)

    # Ejecutamos main.py una vez por caso, con el mismo Python que lanzó el lote.
    for name, _, args in CASES:
        run_id = f"{batch_dir.name}_{name}"
        # *args y *GRID añaden las opciones del caso y de la malla a la orden.
        # check=True detiene el lote si falla un caso, antes de generar la comparativa.
        subprocess.run(
            [sys.executable, main_script, *args, *GRID,
             "--run-id", run_id, "--save-data", "resultados.npz"],
            check=True,
        )
        # main.py guarda cada caso directamente en results/. Reunimos el lote en una carpeta.
        (BASE_RESULTS_DIR / run_id).rename(batch_dir / name)

    plot_comparison(batch_dir)
    print(f"\nComparativas guardadas en {batch_dir}")


if __name__ == "__main__":
    main()

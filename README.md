# Ecuación de Schrödinger dependiente del tiempo en 1D

![Animación de un paquete de onda que incide sobre tres barreras, con el perfil de densidad, el mapa espacio-temporal y las poblaciones por región](assets/red-de-barreras.gif)

*Un paquete gaussiano incide desde la izquierda sobre tres barreras rectangulares. La animación muestra cómo se reparte la probabilidad antes, durante y después del encuentro.*

Este proyecto de **Herramientas Científicas** simula en Python la evolución de paquetes de onda mediante el método de **Crank–Nicolson**. Incluye la partícula libre, una barrera rectangular, redes de barreras y un potencial puntual de Dirac. La [memoria del proyecto](mem_tex/main.pdf) desarrolla la teoría y discute los resultados.

## Metodología

1. **Preparar la simulación.** El programa divide el dominio y el tiempo en una malla uniforme. Sobre ella construye el paquete gaussiano inicial y evalúa el potencial $V(x)$.
2. **Avanzar la onda.** Las diferencias finitas aproximan la segunda derivada espacial de la ecuación de Schrödinger. Crank–Nicolson relaciona dos instantes consecutivos. En cada paso se resuelve un sistema de ecuaciones que acopla cada nodo con sus dos vecinos. La onda se fija a cero en los extremos del dominio.
3. **Medir la probabilidad.** A partir de $\lvert\psi(x,t)\rvert^2$ se integran tres regiones: izquierda, interior y derecha del potencial. El interior de una red incluye los huecos entre barreras. Se comprueba que la suma de las tres poblaciones reproduce la norma total.
4. **Comprobar el resultado.** Para la partícula libre se compara la evolución con la solución analítica. Variar los pasos espacial y temporal permite estudiar cómo disminuye el error. En los casos con barreras también conviene comprobar que los extremos del dominio no devuelvan ondas a la región de medida.

Las poblaciones indican **dónde está la probabilidad en cada instante**. Para un paquete incidente desde la izquierda, la población izquierda incluye al paquete que todavía se acerca a la barrera. Cuando las ondas salientes se han separado, las poblaciones izquierda y derecha permiten estimar la reflexión $R$ y la transmisión $T$, respectivamente.

## Cómo leer las figuras

En la animación, la fila superior muestra el perfil de densidad frente a la posición y el mapa de su evolución en el tiempo. Las curvas de la fila inferior avanzan hasta el instante mostrado y siguen la probabilidad a la izquierda, dentro de la red y a la derecha. En el último fotograma, las poblaciones son **27,48 %** a la izquierda, **3,17 %** dentro de la red y **69,35 %** a la derecha.

| Figura | Qué observar |
| --- | --- |
| [Partícula libre](results/memoria_particula_libre/particula_libre_ev_temporal.pdf) y [anchura](results/memoria_particula_libre/comparativesigmavalues.pdf) | El centro del paquete avanza y la distribución se ensancha. La anchura numérica se compara con la predicción analítica. |
| [Convergencia espacial](results/memoria_particula_libre/convergenciaespacial.pdf) y [temporal](results/memoria_particula_libre/convergenciatemporal.pdf) | Se mide cómo cambia el error al refinar la malla, variando un paso cada vez. |
| [Barrera rectangular](results/memoria_barrera_v0_2/barrera_de_potencial_ev_temporal.pdf) y [sus poblaciones](results/memoria_barrera_v0_2/reflection_transmission.pdf) | El mapa distingue las ramas reflejada y transmitida. Las curvas muestran el reparto de probabilidad durante el choque. |
| [Red de tres barreras](results/memoria_red_3_ampliada/red_de_barreras_ev_temporal.pdf) | Las bandas marcan cada barrera. Las ramas que salen de una pueden volver a encontrarse e interferir. |
| [Potencial de Dirac](results/memoria_dirac_v0_2/potencial_de_dirac_ev_temporal.pdf) | Un obstáculo puntual también produce una rama reflejada y otra transmitida. Su región interior tiene anchura cero. |
| [Barrido de altura](results/memoria_barrido_altura/barrido_altura_barrera.pdf) y [de anchura](results/memoria_barrido_anchura/barrido_anchura_barrera.pdf) | Cada punto corresponde a una simulación. El panel de balance muestra la diferencia entre la suma de poblaciones y la norma total. |
| [Mapas comparativos](results/memoria_comparacion_mapas.pdf) y [poblaciones comparativas](results/memoria_comparacion_poblaciones.pdf) | Siete casos muestran el efecto de cambiar el potencial o lanzar dos paquetes. Una escala común permite comparar los paneles. |

## Ejecutar el proyecto

Desde la raíz del repositorio, instala las dependencias de Python:

```bash
python -m pip install "numpy>=2" scipy matplotlib pandas SciencePlots pillow
```

El estilo de las figuras usa LaTeX para dibujar el texto. Hace falta tener una distribución de LaTeX disponible en el sistema.

```bash
python src/main.py free                      # Partícula libre
python src/main.py free --convergence-study  # Partícula libre y convergencia
python src/main.py barrier --V0 2            # Una barrera rectangular
python src/batch_analysis.py                 # Siete casos y dos figuras comparativas
```

Para reproducir el caso de la animación principal:

```bash
python src/main.py lattice --packets 1 --x0 -15 --k0 2 --sigma 1 \
    --V0 1 --x1 -2 --x2 -1 --n-barriers 3 --gap 2 \
    --xmin -60 --xmax 70 --tf 20 --dx 0.05 --dt 0.01 --animate
```

Cada ejecución guarda sus figuras en una subcarpeta de `results/`. Con `--save-data resultados.npz` se guardan también la malla, la densidad y las poblaciones cuando el estudio las calcula. El lote agrupa las simulaciones en `results/lote_<fecha>/`.

## Dónde está el código

- [main.py](src/main.py) recibe los parámetros y elige qué estudio ejecutar.
- [studies.py](src/studies.py) prepara cada caso y llama al integrador.
- [crank_nicolson.py](src/crank_nicolson.py) calcula la evolución de la función de onda.
- [analysis.py](src/analysis.py) obtiene la densidad, la norma y las poblaciones.
- [plotting.py](src/plotting.py), [animations.py](src/animations.py) y [batch_analysis.py](src/batch_analysis.py) generan las figuras, el GIF y las comparativas.

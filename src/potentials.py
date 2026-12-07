import warnings

import numpy as np


def _check_domain(x: np.ndarray, left: float, right: float) -> None:
    """ Captación de errores sobre el array de posiciones para generar la barrera.

    La barrera debe tener al menos un nodo espacial interior y el potencial debe
    estar contenido dentro del dominio espacial.
    """
    if x.size < 3:
        raise ValueError("La malla necesita al menos un nodo espacial interior.")
    if not x[0] <= left <= right <= x[-1]:
        raise ValueError("El potencial debe estar completamente dentro del dominio espacial.")


def dirac_position(x: np.ndarray, x0: float) -> float:
    """ Ajusta la delta de Dirac al nodo más cercano que usa el Hamiltoniano.

    Si el x0 cayese entre dos nodos, esta función elige el más cercano y sitúa
    la delta en su posición.
    """
    _check_domain(x, x0, x0)

    # Comprobación de pertenencia al interior del dominio
    if not x[0] < x0 < x[-1]:
        raise ValueError("La delta de Dirac debe estar en el interior del dominio.")

    # x[1:-1] contiene solo los nodos interiores, sin los dos extremos.
    # np.abs calcula la distancia de cada uno a x0 y np.argmin devuelve
    # el índice del más cercano dentro de ese tramo (el primero si hay empate).
    # Sumamos 1 porque el tramo empieza en x[1], y devolvemos la posición
    # del nodo en la malla original como float, no su índice.
    return float(x[1 + np.argmin(np.abs(x[1:-1] - x0))])


def delta_dirac(x: np.ndarray, V0: float, x0: float) -> np.ndarray:
    if not np.isfinite(V0):
        raise ValueError("La intensidad de Dirac debe ser finita.")
    position = dirac_position(x, x0)
    dx = x[1] - x[0]
    V = np.zeros_like(x, dtype=float)
    V[np.searchsorted(x, position)] = V0 / dx
    return V


def lattice_intervals(
    x1: float,
    x2: float,
    n_obstacles: int,
    gap: float,
) -> tuple[tuple[float, float], ...]:
    """ Define las caras de la red, anclada en x1. Sin huecos hay una sola meseta. """
    width = x2 - x1     # anchura de la red

    # Casos de captación de errores
    if not np.isfinite(width) or width <= 0:
        raise ValueError("La anchura de las barreras debe ser positiva y finita.")
    if not isinstance(n_obstacles, (int, np.integer)) or n_obstacles < 1:
        raise ValueError("El número de barreras debe ser un entero positivo.")
    if not np.isfinite(gap) or gap < 0:
        raise ValueError("La separación entre barreras debe ser finita y no negativa.")
    if n_obstacles == 1:
        return ((x1, x2),)  # una única barrera
    if gap == 0:
        return ((x1, x2 + (n_obstacles - 1) * width),)  # una meseta de anchura proporcional al número de obstáculos de la red

    period = width + gap    # paso para generar la red equiespaciada
    # Iteramos un número fijo de obstáculos y generamos la tupla
    return tuple(
        (x1 + i * period, x2 + i * period)
        for i in range(n_obstacles)
    )


def sample_rectangles(
    x: np.ndarray,
    V0: float,
    intervals: tuple[tuple[float, float], ...],
) -> np.ndarray:
    """ Construye el potencial rectangular evaluado en los puntos de la malla.

    Cada par (izquierda, derecha) de `intervals` delimita una barrera.
    Los intervalos deben venir ordenados de izquierda a derecha y debe
    haber al menos uno, como en la salida de `lattice_intervals`.

    El resultado tiene la misma forma que `x`: vale `V0` en los puntos
    que caen dentro de alguna barrera, incluidas sus caras, y 0 fuera.
    El aviso de resolución indica qué barrera o hueco tiene menos de dos
    puntos útiles de la malla. La simulación puede continuar.

    Ejemplo con dos barreras separadas por un hueco:

    >>> x = np.arange(-1, 7, dtype=float)
    >>> sample_rectangles(x, 2.0, ((0.0, 1.0), (4.0, 5.0)))
    array([0., 2., 2., 0., 0., 2., 2., 0.])
    """
    if not np.isfinite(V0):
        raise ValueError("La altura de la barrera debe ser finita.")

    # Las caras exteriores de la red deben quedar dentro de la malla.
    _check_domain(x, left=intervals[0][0], right=intervals[-1][1])
    # Para medir la resolución excluimos los extremos del dominio:
    # Crank-Nicolson fija allí la onda a cero.
    interior = x[1:-1]
    # Un booleano por cada punto de x. Al empezar, no hay barreras marcadas.
    active = np.zeros_like(x, dtype=bool)
    low_resolution = []

    # i numera las barreras desde 1 (start=1). Como los índices de la tupla
    # empiezan en 0, intervals[i] es la siguiente barrera, si existe.
    for i, (left, right) in enumerate(intervals, start=1):
        # inside marca los puntos de la barrera actual. El «o» lógico (|=)
        # añade esos puntos a active y conserva las marcas de otras barreras.
        inside = (x >= left) & (x <= right)     # puntos interiores
        active |= inside
        if np.count_nonzero(inside[1:-1]) < 2:
            low_resolution.append(f"barrera {i}")

        if i < len(intervals):
            next_left = intervals[i][0]
            # El hueco solo contiene puntos estrictamente entre las caras:
            # las caras mismas ya pertenecen a las barreras.
            if np.count_nonzero((interior > right) & (interior < next_left)) < 2:
                low_resolution.append(f"hueco {i}")

    # Si V0 es cero, el potencial es nulo y la resolución de esas caras no importa.
    if low_resolution and V0 != 0:
        warnings.warn(
            "Menos de dos nodos interiores en: " + ", ".join(low_resolution)
            + ". Refina dx para resolver esta geometría.",
            RuntimeWarning,
            stacklevel=2,
        )
    # Traducimos la máscara de booleanos active a valores de potencial: V0 donde es True, 0 donde es False.
    return np.where(active, V0, 0.0)


# A partir de la función sample_rectangles() anterior es sencillo generar los
# casos de barrera individual simple o red de barreras con un cierto gap y
# número de obstáculos.

def rectangular_barrier(
    x: np.ndarray,
    V0: float,
    x1: float,
    x2: float,
) -> np.ndarray:
    """ Construye un único obstáculo rectangular de altura V0 entre x1 y x2. """
    return sample_rectangles(x, V0, lattice_intervals(x1, x2, 1, 0.0))


def barrier_lattice(
    x: np.ndarray,
    V0: float,
    x1: float,
    x2: float,
    n_obstacles: int,
    gap: float,
) -> np.ndarray:
    """ Construye una red de n_obstacles obstáculos rectangulares con altura V0 y un cierto gap. """
    return sample_rectangles(x, V0, lattice_intervals(x1, x2, n_obstacles, gap))

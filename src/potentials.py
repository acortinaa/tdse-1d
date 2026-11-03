import numpy as np

def delta_dirac(
        x: np.ndarray,
        V0 :float,
        x0 : float,
)-> np.ndarray :
    return np.where(x==x0, V0, 0.0)


def rectangular_barrier(
        x: np.ndarray,
        V0: float,
        x1: float,
        x2: float,
) -> np.ndarray:

    return np.where(
        (x >= x1) & (x <= x2),
        V0,
        0.0,
    )


def barrier_lattice(
        x: np.ndarray,
        V0: float,
        x1: float,
        x2: float,
        n_obstacles: int,
        gap: float,
) -> np.ndarray:

    barrier_width = x2 - x1
    period = barrier_width + gap

    V = np.zeros_like(x)

    for i in range(n_obstacles):

        x1_i = x1 + period * i
        x2_i = x1_i + barrier_width

        V += rectangular_barrier(
            x,
            V0,
            x1_i,
            x2_i,
        )

    return V

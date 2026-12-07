#!/usr/bin/env python
import numpy as np
from scipy.sparse import diags  # Construye una matriz a partir de sus diagonales
from scipy.sparse.linalg import splu


def crank_nicolson(
    x: np.ndarray,
    t: np.ndarray,
    psi0: np.ndarray,
    V: np.ndarray,
    *,      # implica necesariamente indicar el nombre al llamar a los valores de los
            # argumentos siguientes
    final_only: bool = False,
) -> np.ndarray:
    """
    Resuelve numéricamente la ecuación de Schrödinger dependiente del
    tiempo en una dimensión mediante el esquema de Crank-Nicolson.

    Se emplean diferencias finitas centradas para aproximar la segunda
    derivada espacial y una discretización temporal implícita de tipo
    Crank-Nicolson. En cada paso temporal se resuelve un sistema de
    ecuaciones lineales con matrices tridiagonales dispersas.

    Se imponen condiciones de contorno de Dirichlet homogéneas,
    manteniendo la función de onda nula en los extremos del dominio.

    Parameters
    ----------
    x : np.ndarray
        Mallado espacial uniforme.
    t : np.ndarray
        Mallado temporal uniforme.
    psi0 : np.ndarray
        Función de onda inicial, evaluada sobre el mallado espacial.
    V : np.ndarray
        Potencial externo evaluado sobre el mallado espacial.
    final_only : bool, optional
        Si es True, devuelve solo la función de onda del último instante.
        Especialmente útil si se busca realizar un estudio de convergencia en el
        que solo interesase el último valor de estado. Si no, una malla muy fina
        implicaría un almacenamiento en memoria muy pesado de hasta varios GB.

    Returns
    -------
    np.ndarray
        Matriz compleja de dimensiones (len(t), len(x)) que contiene
        la evolución temporal de la función de onda. Cada fila
        corresponde a un instante y cada columna a una posición. Con
        final_only=True, el resultado es un vector de longitud len(x).
    """

    # Discretización espacial y temporal.
    delta_x = x[1] - x[0]
    delta_t = t[1] - t[0]

    # Los extremos permanecen a cero y solo se guardan las filas solicitadas.
    state = np.zeros(len(x), dtype=complex)
    state[1:-1] = psi0[1:-1]
    history = None

    # Si se indica final_only = False se almacena en el primer valor de history el estado:
    if not final_only:
        history = np.empty((len(t), len(x)), dtype=complex)
        history[0] = state

    # Parámetro auxiliar para la expresión de las matrices.
    r = delta_t / (4 * delta_x**2)
    n = len(x)

    # Excluimos los extremos, donde se imponen condiciones de
    # contorno homogéneas (psi = 0).
    V_interior = V[1:-1]

    # Diagonales principales de las matrices del esquema.
    main_A = 1 + 2j * r + 0.5j * delta_t * V_interior
    main_B = 1 - 2j * r - 0.5j * delta_t * V_interior

    # Diagonales secundarias: proceden de la discretización
    # de la segunda derivada espacial mediante diferencias centradas.
    off_A = (-1j * r) * np.ones(n - 3)
    off_B = (+1j * r) * np.ones(n - 3)

    # Construimos las matrices tridiagonales dispersas A y B.
    A = diags([off_A, main_A, off_A], [-1, 0, 1], format="csc")
    B = diags([off_B, main_B, off_B], [-1, 0, 1], format="csc")

    # A es constante y su factorización se reutiliza en todos los pasos.
    solve = splu(A).solve
    for i in range(1, len(t)):
        rhs = B @ state[1:-1]
        state[1:-1] = solve(rhs)
        if history is not None:
            # si final_only = False se guarda iterativamente el estado para cada paso del método
            history[i] = state

    return state if history is None else history

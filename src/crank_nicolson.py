#!/usr/bin/env python
import numpy as np
from scipy.sparse import diags  # Construye una matriz a partir de sus diagonales
from scipy.sparse.linalg import spsolve  # Resuelve un sistema lineal de la forma Ax = b


def crank_nicolson(
    x: np.ndarray,
    t: np.ndarray,
    psi0: np.ndarray,
    V: np.ndarray,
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

    Returns
    -------
    np.ndarray
        Matriz compleja de dimensiones (len(t), len(x)) que contiene
        la evolución temporal de la función de onda. Cada fila
        corresponde a un instante y cada columna a una posición.
    """

    # Discretización espacial y temporal.
    delta_x = x[1] - x[0]
    delta_t = t[1] - t[0]

    # Inicializamos la matriz de evolución temporal y aplicamos
    # la condición inicial en los puntos interiores del dominio.
    psi = np.zeros((len(t), len(x)), dtype=complex)
    psi[0, 1:-1] = psi0[1:-1]

    # Parámetro auxiliar que simplifica la expresión de las matrices.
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

    # Avanzamos temporalmente resolviendo A * psi(n+1) = B * psi(n).
    for i in range(len(t) - 1):
        rhs = B @ psi[i, 1:-1]
        psi[i + 1, 1:-1] = spsolve(A, rhs)

    return psi

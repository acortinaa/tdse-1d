#!/usr/bin/env python
import numpy as np
from scipy.sparse import diags              # Construye una matriz a partir de sus diagonales
from scipy.sparse.linalg import spsolve     # Resuelve un sistema lineal de la forma Ax = b

def crank_nicolson(
        x: np.ndarray,
        t: np.ndarray,
        psi0: np.ndarray,
        V: np.ndarray,
) -> np.ndarray:
    ''' Aplica un método implícito de diferencias finitas sobre un mallado discretizado de x y t, teniendo en cuenta una condición inicial psi0 '''
    # i \psi_t = -1/2 * \psi_xx + V(x) * \psi

    delta_x = x[1] - x[0]
    delta_t = t[1] - t[0]

    # Inicializamos el vector columna para el estado
    psi = np.zeros((len(t), len(x)), dtype=complex)   # Se debe inicializar con tipo complejo, no como float por defecto

    # con condición inicial
    psi[0, 1:-1] = psi0[1:-1]

    # Definimos, por simplicidad
    r = delta_t / ( 4 * delta_x**2 )

    # de modo que podamos definir los distintos sumandos como
    n = len(x)

    V_interior = V[1:-1]

    main_A = (
        1
        + 2j * r
        + 0.5j * delta_t * V_interior
    )

    main_B = (
        1
        - 2j * r
        - 0.5j * delta_t * V_interior
    )

    off_A = (-1j * r) * np.ones(n - 3)
    off_B = (+1j * r) * np.ones(n - 3)

    # Construimos las matrices A y B:
    A = diags([off_A, main_A, off_A],
              [-1, 0, 1],
              format = "csc"
              )
    B = diags([off_B, main_B, off_B],
              [-1, 0, 1],
              format = "csc"
              )

    for i in range(len(t) - 1):
        psi[i+1, 1:-1] = spsolve(A, B @ psi[i, 1:-1])

    return psi

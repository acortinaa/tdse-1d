import numpy as np


def split_step_fourier(
    coords: tuple[np.ndarray, ...],
    t: np.ndarray,
    psi0: np.ndarray,
    V: np.ndarray,
    save_every: int = 10,
) -> dict:
    """Evoluciona la ecuación de Schrödinger mediante Fourier split-step.

    Supone hbar = m = 1, una malla uniforme y un potencial real
    independiente del tiempo. Utiliza condiciones periódicas.

    Guarda la densidad de probabilidad cada `save_every` pasos,
    además del estado inicial y el final.
    """
    coords = tuple(np.asarray(axis, dtype=float) for axis in coords)
    t = np.asarray(t, dtype=float)
    psi = np.asarray(psi0, dtype=complex).copy()
    V = np.asarray(V)

    # Comprobamos la dimensionalidad.
    if len(coords) != psi.ndim or V.shape != psi.shape:
        raise ValueError(
            "coords, psi0 y V deben tener dimensiones compatibles."
        )

    if any(len(axis) != n for axis, n in zip(coords, psi.shape)):
        raise ValueError("La forma de psi0 no coincide con las coordenadas.")

    if any(len(axis) < 2 for axis in coords):
        raise ValueError("Cada dimensión necesita al menos dos puntos.")

    if not isinstance(save_every, int) or save_every < 1:
        raise ValueError("save_every debe ser un entero positivo.")

    if len(t) < 2:
        raise ValueError("La malla temporal necesita al menos dos puntos.")

    if not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
        raise ValueError("Los tiempos deben ser finitos y crecientes.")

    if not np.allclose(np.diff(t), np.diff(t)[0]):
        raise ValueError("La malla temporal debe ser uniforme.")

    if not np.all(np.isfinite(psi)) or not np.all(np.isfinite(V)):
        raise ValueError("psi0 y V deben contener valores finitos.")

    if np.iscomplexobj(V) and not np.allclose(V.imag, 0.0):
        raise ValueError("Este solver requiere un potencial real.")

    V = V.real.astype(float, copy=False)

    # Comprobamos que todas las coordenadas sean uniformes.
    spacings = []

    for axis in coords:
        differences = np.diff(axis)

        if not np.all(differences > 0):
            raise ValueError("Las coordenadas deben ser crecientes.")

        if not np.allclose(differences, differences[0]):
            raise ValueError("La malla espacial debe ser uniforme.")

        spacings.append(differences[0])

    dt = t[1] - t[0]
    dV = np.prod(spacings)

    # Normalización discreta compatible con la malla FFT.
    norm0 = np.sum(np.abs(psi) ** 2) * dV

    if not np.isfinite(norm0) or norm0 <= 0:
        raise ValueError("La norma inicial debe ser positiva y finita.")

    psi /= np.sqrt(norm0)

    # |k|² = kx² + ky² + kz², generalizado a cualquier dimensión.
    k_squared = np.zeros(psi.shape, dtype=float)

    for axis_index, (axis, spacing) in enumerate(
        zip(coords, spacings)
    ):
        k = 2.0 * np.pi * np.fft.fftfreq(
            len(axis),
            d=spacing,
        )

        shape = [1] * psi.ndim
        shape[axis_index] = len(k)

        k_squared += k.reshape(shape) ** 2

    # Factores de evolución.
    phase_kinetic = np.exp(-0.5j * dt * k_squared)
    phase_potential = np.exp(-0.5j * dt * V)

    # Guardamos el estado inicial.
    saved_times = [t[0]]
    densities = [np.abs(psi) ** 2]

    normalization = np.empty(len(t))
    normalization[0] = np.sum(np.abs(psi) ** 2) * dV

    for step in range(1, len(t)):
        # Medio paso con el potencial.
        psi *= phase_potential

        # Paso completo con la energía cinética en Fourier.
        psi_k = np.fft.fftn(psi)
        psi_k *= phase_kinetic
        psi = np.fft.ifftn(psi_k)

        # Segundo medio paso con el potencial.
        psi *= phase_potential

        # Seguimiento de la norma.
        normalization[step] = np.sum(np.abs(psi) ** 2) * dV

        # Guardamos solamente los estados solicitados.
        if step % save_every == 0 or step == len(t) - 1:
            saved_times.append(t[step])
            densities.append(np.abs(psi) ** 2)

    return {
        "t_saved": np.asarray(saved_times),
        "density": np.asarray(densities),
        "normalization": normalization,
        "psi_final": psi,
    }

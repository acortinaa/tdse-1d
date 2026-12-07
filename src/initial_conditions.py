from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GaussianPacket:
    """ Parámetros de un paquete de onda gaussiano.

    Attributes
    ----------
    center : tuple de float
        Coordenadas del centro, una por eje.
    k0 : tuple de float
        Componentes del vector de onda, que determinan la variación lineal
        de la fase respecto al centro en cada eje.
    sigma : tuple de float
        Desviación estándar de la densidad gaussiana no truncada en cada eje.
    amplitude : complex
        Factor complejo que se aplica al paquete después de normalizarlo
        sobre la malla. Por defecto, vale ``1 + 0j``.

    Raises
    ------
    ValueError
        Si ``center``, ``k0`` y ``sigma`` no tienen la misma dimensión no
        nula, contienen componentes no finitas o alguna anchura no es positiva.
    """

    center: tuple[float, ...]
    k0: tuple[float, ...]
    sigma: tuple[float, ...]
    amplitude: complex = 1.0 + 0.0j

    def __post_init__(self):
        """ Valida los parámetros por eje al crear el paquete. """
        # Comprueba primero las longitudes para poder validar las tres tuplas juntas.
        if not self.center or not (len(self.center) == len(self.k0) == len(self.sigma)):
            raise ValueError("center, k0 y sigma deben tener la misma dimensión.")

        if not np.all(np.isfinite([self.center, self.k0, self.sigma])):
            raise ValueError("Las posiciones, momentos y anchuras deben ser finitos.")

        if any(s <= 0 for s in self.sigma):
            raise ValueError("Las anchuras sigma deben ser positivas.")


def integrate_grid(f, coords):
    """ Integra valores muestreados en una malla cartesiana por la regla trapezoidal.

    Parameters
    ----------
    f : array_like
        Valores reales o complejos de la función en la malla. El eje ``i``
        debe corresponder al vector ``coords[i]``.
    coords : secuencia de vectores unidimensionales
        Coordenadas de muestreo, un vector por eje. Los puntos no necesitan
        estar equiespaciados y se usan en el orden proporcionado.

    Returns
    -------
    escalar
        Integral numérica sobre todos los ejes de la malla.

    Raises
    ------
    ValueError
        Si la forma de ``f`` no coincide con ``tuple(len(x) for x in coords)``.
    """

    result = np.asarray(f)

    if result.shape != tuple(len(x) for x in coords):
        raise ValueError("La forma de la función no coincide con la malla.")

    # Cada integración elimina un eje. Empezar por el último conserva los
    # índices de los ejes que aún quedan por integrar.
    for i in reversed(range(len(coords))):
        result = np.trapezoid(result, x=coords[i], axis=i)

    return result.item()


def normalize(psi, coords):
    """ Reescala una función de onda para que la integral de ``abs(psi)**2`` sea 1.

    Parameters
    ----------
    psi : numpy.ndarray
        Valores reales o complejos de la función de onda sobre la malla.
    coords : secuencia de vectores unidimensionales
        Coordenadas de la malla, un vector por eje de ``psi``. Para calcular
        la norma habitual, los puntos de cada eje se dan en orden creciente.

    Returns
    -------
    numpy.ndarray
        Función de onda normalizada en la misma malla, sin modificar ``psi``.

    Raises
    ------
    ValueError
        Si la forma de ``psi`` no coincide con la malla o si la integral
        usada para normalizar no es positiva y finita.
    """

    # La integral de la densidad es el cuadrado de la norma, no la norma.
    norm = np.real(integrate_grid(np.abs(psi) ** 2, coords))

    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("La norma debe ser positiva y finita.")

    return psi / np.sqrt(norm)


def resolve_packet_positions(
    x0: float,
    x0_positions: tuple[float, ...],
    n_packets: int,
) -> tuple[float, ...]:
    """Devuelve las posiciones iniciales de los paquetes en una dimensión.

    Parameters
    ----------
    x0 : float
        Posición de respaldo cuando se pide un solo paquete y no se indica
        ninguna posición explícita.
    x0_positions : tuple de float
        Posiciones explícitas, en el orden en que se crearán los paquetes.
        Una tupla no vacía tiene prioridad sobre ``x0``.
    n_packets : int
        Número de paquetes solicitado.

    Returns
    -------
    tuple de float
        Una posición por paquete, en el orden indicado.

    Raises
    ------
    ValueError
        Si el número de posiciones resultante no coincide con ``n_packets``.
        Para varios paquetes, debe proporcionarse una posición por paquete.
    """

    # El valor de respaldo aporta una sola posición; no se replica.
    positions = x0_positions or (x0,)

    if len(positions) != n_packets:
        raise ValueError("El número de posiciones x0 debe coincidir con n_packets.")

    if n_packets > 1 and not x0_positions:
        raise ValueError("Debe indicar una posición x0 por cada paquete.")

    return positions


def build_gaussian_packets(
    x0_positions: tuple[float, ...],
    k0: float,
    sigma: float,
) -> list[GaussianPacket]:
    """Crea un paquete gaussiano unidimensional por cada posición inicial.

    Parameters
    ----------
    x0_positions : tuple de float
        Centros de los paquetes, en el orden de creación.
    k0 : float
        Número de onda del primer paquete. Los siguientes alternan entre
        ``-k0`` y ``k0``. Si es cero, todos tienen fase espacial constante.
    sigma : float
        Anchura común: desviación estándar de la densidad no truncada.

    Returns
    -------
    list de GaussianPacket
        Paquetes en el mismo orden que ``x0_positions``, todos con amplitud
        unitaria.

    Raises
    ------
    ValueError
        Si no se indica ninguna posición, si algún parámetro no es finito
        o si ``sigma`` no es positiva.
    """

    if not x0_positions:
        raise ValueError("Debes proporcionar al menos una posición inicial.")

    # En 1D, cada parámetro espacial se representa con una tupla de un elemento.
    return [
        GaussianPacket(
            center=(x0,),
            k0=(k0 if index % 2 == 0 else -k0,),
            sigma=(sigma,),
        )
        for index, x0 in enumerate(x0_positions)
    ]


def gaussian_packet(coords, packet):
    """Evalúa un paquete de onda gaussiano complejo sobre una malla cartesiana.

    Parameters
    ----------
    coords : secuencia de numpy.ndarray
        Vectores unidimensionales de coordenadas, uno por eje de la malla.
    packet : GaussianPacket
        Centro, vector de onda ``k0`` y anchura ``sigma`` por eje, además de
        la amplitud compleja. En cada eje, ``sigma`` es la desviación estándar
        de la densidad gaussiana en el dominio no truncado y ``k0`` determina
        la fase lineal respecto al centro.

    Returns
    -------
    numpy.ndarray
        Función de onda compleja de forma ``tuple(len(x) for x in coords)``.
        Antes de multiplicarla por ``packet.amplitude``, se normaliza para
        que la integral de su módulo al cuadrado sobre la malla sea 1 según
        la regla trapezoidal. Tras aplicar la amplitud, esa integral es
        ``abs(packet.amplitude)**2`` salvo error numérico, si la amplitud es
        finita y no hay desbordamiento.

    Raises
    ------
    ValueError
        Si el número de ejes no coincide con la dimensión del paquete o si
        la integral usada para normalizar no es positiva y finita.
    """

    ndim = len(coords)

    if ndim != len(packet.center):
        raise ValueError("La dimensión del paquete no coincide con la malla.")

    # Creamos el espacio para una función de onda compleja con la forma de la malla
    psi = np.ones(tuple(len(x) for x in coords), dtype=complex)

    for i, (x, x0, k0, sigma) in enumerate(
        zip(coords, packet.center, packet.k0, packet.sigma)
    ):
        # Preparamos la coordenada para poder utilizar broadcasting
        shape = [1] * ndim
        shape[i] = len(x)
        dx = x.reshape(shape) - x0

        # Envolvente gaussiana y fase
        psi *= np.exp(-(dx**2) / (4 * sigma**2) + 1j * k0 * dx)

    return packet.amplitude * normalize(psi, coords)


def build_initial_state(coords, packets):
    """Construye el estado inicial como una superposición coherente de paquetes.

    Cada paquete se evalúa y se normaliza sobre la misma malla antes de
    aplicarle su amplitud compleja. Se suman las funciones de onda, no sus
    densidades, por lo que las fases relativas pueden producir interferencia.
    La suma se normaliza como un todo.

    Parameters
    ----------
    coords : secuencia de numpy.ndarray
        Vectores unidimensionales de coordenadas, uno por eje de la malla
        cartesiana.
    packets : secuencia no vacía de GaussianPacket
        Paquetes que se van a superponer. La dimensión de cada paquete debe
        coincidir con el número de ejes de la malla.

    Returns
    -------
    numpy.ndarray
        Función de onda compleja de forma ``tuple(len(x) for x in coords)``.
        La integral de su módulo al cuadrado sobre la malla, calculada con
        la regla trapezoidal, es 1 salvo error numérico.

    Raises
    ------
    ValueError
        Si no se proporciona ningún paquete, si algún paquete no coincide
        con la dimensión de la malla o si la integral usada para normalizar
        un paquete o la suma no es positiva y finita. Esto último puede
        ocurrir, por ejemplo, si los paquetes se cancelan por completo.
    """

    if not packets:
        raise ValueError("Debes proporcionar al menos un paquete.")

    # Construimos el estado inicial como suma de paquetes gaussianos generados
    # por gaussian_packet()
    psi0 = sum(
        (gaussian_packet(coords, packet) for packet in packets),
        start=np.zeros(
            tuple(len(x) for x in coords),
            dtype=complex,
        ),
    )

    # Normalizamos la función de onda inicial psi0
    return normalize(psi0, coords)

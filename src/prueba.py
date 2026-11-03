import numpy as np

from initial_conditions import (
    GaussianPacket,
    gaussian_packet,
    build_initial_state,
    integrate_grid,
)

x = np.linspace(-40.0, 90.0, 2601)

packet = GaussianPacket(
    center=(-10.0,),
    k0=(2.0,),
    sigma=(1.0,),
)

psi0 = gaussian_packet(
    coords=(x,),
    packet=packet,
)

print("Forma de psi0:", psi0.shape)

norm = integrate_grid(
    np.abs(psi0) ** 2,
    (x,),
)

print(f"Norma del paquete: {norm:.12f}")

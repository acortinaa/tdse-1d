import sympy as sp

k, x, t = sp.symbols("k x t", real=True)
k0, sigma = sp.symbols("k0 sigma", positive=True, real=True)

omega = k**2 / 2

A = sp.exp(-(k - k0)**2 / (4 * sigma**2))

integrand = A * sp.exp(sp.I * (k*x - omega*t))

psi = sp.integrate(integrand, (k, -sp.oo, sp.oo))

sp.simplify(psi)

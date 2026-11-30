import numpy as np

def crear_malla(L, N):
    if L <= 0: raise ValueError("L debe ser positiva")
    if N < 3: raise ValueError("N debe ser al menos 3")
    dx = L / (N - 1)
    x = np.linspace(0, L, N)
    return x, dx
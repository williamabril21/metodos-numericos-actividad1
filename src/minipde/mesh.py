import numpy as np


def crear_malla(L, N):

    # Validar la longitud del dominio
    if not np.isfinite(L) or L <= 0:
        raise ValueError("L debe ser positiva y finita")

    # Validar el número de nodos
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)):
        raise ValueError("N debe ser un número entero")

    if N < 3:
        raise ValueError("N debe ser al menos 3")

    # Calcular el tamaño de la malla
    dx = L / (N - 1)

    # Generar los nodos
    x = np.linspace(0, L, N)

    # Validar el tamaño de la malla
    if len(x) != N:
        raise ValueError("Número de nodos incorrecto")

    # Validar el orden de los nodos
    if not np.all(np.diff(x) > 0):
        raise ValueError("Los nodos deben ser crecientes")

    return x, dx
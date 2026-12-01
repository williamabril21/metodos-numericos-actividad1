import numpy as np
from .mesh import crear_malla
from .boundary_conditions import aplicar_dirichlet, aplicar_robin


def assemble_system(N, L, k_func, q_func, u0, h, u_inf):

    # 1. Crear y validar la malla
    x, dx = crear_malla(L, N)

    # 2. Validar los parámetros físicos
    if not np.isfinite(h) or h < 0:
        raise ValueError("h debe ser no negativo y finito")

    if not np.isfinite(u0):
        raise ValueError("u0 debe ser finito")

    if not np.isfinite(u_inf):
        raise ValueError("u_inf debe ser finito")

    # 3. Validar la conductividad y la fuente
    k_values = np.array([k_func(xi) for xi in x])
    q_values = np.array([q_func(xi) for xi in x])

    if k_values.shape != (N,):
        raise ValueError("Tamaño incorrecto de k")

    if q_values.shape != (N,):
        raise ValueError("Tamaño incorrecto de q")

    if not np.all(np.isfinite(k_values)):
        raise ValueError("La conductividad debe ser finita")

    if np.any(k_values <= 0):
        raise ValueError("La conductividad debe ser positiva")

    if not np.all(np.isfinite(q_values)):
        raise ValueError("La fuente debe ser finita")

    # 4. Inicializar el sistema tridiagonal
    A_lower = np.zeros(N - 1)
    A_main = np.zeros(N)
    A_upper = np.zeros(N - 1)
    b = np.zeros(N)

    # 5. Ensamblar los nodos interiores
    for i in range(1, N - 1):

        # Conductividad mediante media aritmética
        k_izq = 0.5 * (k_values[i-1] + k_values[i])
        k_der = 0.5 * (k_values[i] + k_values[i+1])

        A_lower[i-1] = -k_izq
        A_main[i] = k_izq + k_der
        A_upper[i] = -k_der

        b[i] = q_values[i] * dx**2

    # 6. Aplicar condiciones de contorno
    aplicar_dirichlet(A_main, b, u0)

    aplicar_robin(
        A_lower, A_main, b, x, dx,
        k_func, q_func, h, u_inf
    )

    # 7. Devolver el sistema algebraico
    return A_lower, A_main, A_upper, b, x, dx
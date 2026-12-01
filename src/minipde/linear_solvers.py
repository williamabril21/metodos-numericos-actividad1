import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ============================================================
# 1. VALIDACIÓN DEL SISTEMA ALGEBRAICO
# ============================================================

def validar_sistema(A_lower, A_main, A_upper, b):

    A_lower = np.asarray(A_lower, dtype=float)
    A_main = np.asarray(A_main, dtype=float)
    A_upper = np.asarray(A_upper, dtype=float)
    b = np.asarray(b, dtype=float)

    if b.ndim != 1:
        raise ValueError("b debe ser un vector")

    n = len(b)

    if n < 3:
        raise ValueError("El sistema debe tener al menos 3 nodos")

    if A_main.shape != (n,):
        raise ValueError("Tamaño incorrecto de la diagonal principal")

    if A_lower.shape != (n - 1,):
        raise ValueError("Tamaño incorrecto de la diagonal inferior")

    if A_upper.shape != (n - 1,):
        raise ValueError("Tamaño incorrecto de la diagonal superior")

    for vector in (A_lower, A_main, A_upper, b):
        if not np.all(np.isfinite(vector)):
            raise ValueError("El sistema contiene valores no finitos")

    return A_lower, A_main, A_upper, b


# ============================================================
# 2. SOLVER PROPIO: ALGORITMO DE THOMAS
# ============================================================

def thomas_solver(A_lower, A_main, A_upper, b):

    A_lower, A_main, A_upper, b = validar_sistema(
        A_lower, A_main, A_upper, b
    )

    n = len(b)

    c_prime = np.zeros(n - 1)
    d_prime = np.zeros(n)
    u = np.zeros(n)

    if A_main[0] == 0:
        raise ValueError("Pivote inicial nulo")

    c_prime[0] = A_upper[0] / A_main[0]
    d_prime[0] = b[0] / A_main[0]

    # Eliminación hacia adelante
    for i in range(1, n - 1):

        temp = A_main[i] - A_lower[i-1] * c_prime[i-1]

        if temp == 0 or not np.isfinite(temp):
            raise ValueError("Pivote inválido en Thomas")

        c_prime[i] = A_upper[i] / temp

        d_prime[i] = (
            b[i] - A_lower[i-1] * d_prime[i-1]
        ) / temp

    temp_last = A_main[-1] - A_lower[-1] * c_prime[-1]

    if temp_last == 0 or not np.isfinite(temp_last):
        raise ValueError("Último pivote inválido")

    d_prime[-1] = (
        b[-1] - A_lower[-1] * d_prime[-2]
    ) / temp_last

    # Sustitución hacia atrás
    u[-1] = d_prime[-1]

    for i in range(n - 2, -1, -1):
        u[i] = d_prime[i] - c_prime[i] * u[i+1]

    if not np.all(np.isfinite(u)):
        raise ValueError("La solución contiene valores no finitos")

    return u


# ============================================================
# 3. RESOLUCIÓN Y COMPARACIÓN DE SOLVERS
# ============================================================

def solve_and_compare(A_lower, A_main, A_upper, b):

    A_lower, A_main, A_upper, b = validar_sistema(
        A_lower, A_main, A_upper, b
    )

    # Construcción de la matriz dispersa
    A_sparse = sp.diags(
        [A_lower, A_main, A_upper],
        [-1, 0, 1],
        format="csc"
    )

    # Solución mediante SciPy
    u_scipy = spla.spsolve(A_sparse, b)

    # Solución mediante NumPy
    u_numpy = np.linalg.solve(A_sparse.toarray(), b)

    # Solución mediante el algoritmo de Thomas
    u_thomas = thomas_solver(
        A_lower, A_main, A_upper, b
    )

    # Validar las soluciones
    for u in (u_scipy, u_numpy, u_thomas):
        if not np.all(np.isfinite(u)):
            raise ValueError("Se obtuvo una solución no finita")

    # Comparación de resultados
    diff_numpy = np.max(np.abs(u_scipy - u_numpy))
    diff_thomas = np.max(np.abs(u_scipy - u_thomas))

    return u_scipy, diff_numpy, diff_thomas, A_sparse
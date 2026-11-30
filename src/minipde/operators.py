import numpy as np
from .mesh import crear_malla
from .boundary_conditions import aplicar_dirichlet, aplicar_robin

def assemble_system(N, L, k_func, q_func, u0, h, u_inf):
    x, dx = crear_malla(L, N)
    
    A_lower = np.zeros(N - 1)
    A_main  = np.zeros(N)
    A_upper = np.zeros(N - 1)
    b       = np.zeros(N)
    
    for i in range(1, N - 1):
        k_izq = 0.5 * (k_func(x[i-1]) + k_func(x[i]))
        k_der = 0.5 * (k_func(x[i]) + k_func(x[i+1]))
        A_lower[i-1] = -k_izq
        A_main[i]    = k_izq + k_der
        A_upper[i]   = -k_der
        b[i]         = q_func(x[i]) * (dx**2)
        
    aplicar_dirichlet(A_main, b, u0)
    aplicar_robin(A_lower, A_main, b, x, dx, k_func, q_func, h, u_inf)
    
    return A_lower, A_main, A_upper, b, x, dx
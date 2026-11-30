def aplicar_dirichlet(A_main, b, u0):
    A_main[0] = 1.0
    b[0] = u0

def aplicar_robin(A_lower, A_main, b, x, dx, k_func, q_func, h, u_inf):
    N = len(x)
    k_izq_ultimo = 0.5 * (k_func(x[N-2]) + k_func(x[N-1]))
    A_lower[N-2] = -k_izq_ultimo
    A_main[N-1]  = k_izq_ultimo + h * dx
    b[N-1]       = 0.5 * (dx**2) * q_func(x[N-1]) + u_inf * h * dx
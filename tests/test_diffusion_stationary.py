import pytest
import numpy as np

from minipde.operators import assemble_system
from minipde.linear_solvers import thomas_solver, solve_and_compare
from minipde.models.diffusion_stationary import k_manufacturada, q_manufacturada, exacta_manufacturada

L = 1.0
u0 = 1.0
h = 1.0
u_inf = 9.0

def test_ensamblaje():
    A_lower, A_main, A_upper, b, x, dx = assemble_system(5, L, k_manufacturada, q_manufacturada, u0, h, u_inf)
    assert len(A_main) == 5
    assert A_main[0] == 1.0
    assert b[0] == u0

def test_condicion_robin():
    N = 5
    A_lower, A_main, A_upper, b, x, dx = assemble_system(N, L, k_manufacturada, q_manufacturada, u0, h, u_inf)
    k_izq_ultimo = 0.5 * (k_manufacturada(x[N-2]) + k_manufacturada(x[N-1]))
    assert np.isclose(A_main[-1], k_izq_ultimo + h * dx)

def test_solucion_manufacturada():
    N = 21
    A_lower, A_main, A_upper, b, x, dx = assemble_system(N, L, k_manufacturada, q_manufacturada, u0, h, u_inf)
    u_thomas = thomas_solver(A_lower, A_main, A_upper, b)
    u_ex = exacta_manufacturada(x)
    assert np.max(np.abs(u_thomas - u_ex)) < 1e-3
    u_scipy, _, _, _ = solve_and_compare(A_lower, A_main, A_upper, b)
    assert np.allclose(u_thomas, u_scipy, atol=1e-10)
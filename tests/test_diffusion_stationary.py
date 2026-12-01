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
    # ============================================================
# PRUEBAS ADICIONALES DE VALIDACIÓN
# ============================================================

from minipde.mesh import crear_malla


def test_longitud_invalida():
    with pytest.raises(ValueError):
        crear_malla(-1.0, 21)


def test_numero_nodos_invalido():
    with pytest.raises(ValueError):
        crear_malla(1.0, 2.5)


def test_conductividad_negativa():
    with pytest.raises(ValueError):
        assemble_system(
            21, L, lambda x: -1.0,
            q_manufacturada, u0, h, u_inf
        )


def test_fuente_no_finita():
    with pytest.raises(ValueError):
        assemble_system(
            21, L, k_manufacturada,
            lambda x: np.nan, u0, h, u_inf
        )


def test_coeficiente_robin_invalido():
    with pytest.raises(ValueError):
        assemble_system(
            21, L, k_manufacturada,
            q_manufacturada, u0, -1.0, u_inf
        )


def test_dimensiones_incorrectas():
    with pytest.raises(ValueError):
        thomas_solver(
            np.ones(2),
            np.ones(4),
            np.ones(2),
            np.ones(3)
        )


def test_pivote_nulo():
    with pytest.raises(ValueError):
        thomas_solver(
            np.ones(2),
            np.zeros(3),
            np.ones(2),
            np.ones(3)
        )
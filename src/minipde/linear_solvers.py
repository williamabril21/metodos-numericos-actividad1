import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def thomas_solver(A_lower, A_main, A_upper, b):
    n = len(b)
    c_prime = np.zeros(n - 1)
    d_prime = np.zeros(n)
    u = np.zeros(n)
    
    c_prime[0] = A_upper[0] / A_main[0]
    d_prime[0] = b[0] / A_main[0]
    for i in range(1, n - 1):
        temp = A_main[i] - A_lower[i-1] * c_prime[i-1]
        c_prime[i] = A_upper[i] / temp
        d_prime[i] = (b[i] - A_lower[i-1] * d_prime[i-1]) / temp
        
    temp_last = A_main[-1] - A_lower[-1] * c_prime[-1]
    d_prime[-1] = (b[-1] - A_lower[-1] * d_prime[-2]) / temp_last
    
    u[-1] = d_prime[-1]
    for i in range(n - 2, -1, -1):
        u[i] = d_prime[i] - c_prime[i] * u[i+1]
    return u

def solve_and_compare(A_lower, A_main, A_upper, b):
    A_sparse = sp.diags([A_lower, A_main, A_upper], [-1, 0, 1], format='csc')
    u_scipy = spla.spsolve(A_sparse, b)
    u_numpy = np.linalg.solve(A_sparse.toarray(), b)
    u_thomas = thomas_solver(A_lower, A_main, A_upper, b)
    return u_scipy, np.max(np.abs(u_scipy - u_numpy)), np.max(np.abs(u_scipy - u_thomas)), A_sparse
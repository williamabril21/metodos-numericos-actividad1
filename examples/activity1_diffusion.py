import sys
import os
import numpy as np
import matplotlib.pyplot as plt

# Esta línea conecta las carpetas para que Python encuentre el código de "src"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from minipde.operators import assemble_system
from minipde.linear_solvers import solve_and_compare
from minipde.models.diffusion_stationary import *

def ejecutar_caso(nombre, L, k_func, q_func, u0, h, u_inf, u_exact_func):
    Ns = [21, 41, 81, 161]
    errores_Linf, errores_L2, hs = [], [], []
    
    print("\n" + "="*95)
    print(f"CASO: {nombre.upper()}")
    print("="*95)
    print(f"{'N':<5} | {'h':<8} | {'Error L_inf':<12} | {'Error L2':<12} | {'Orden p':<8} | {'Residuo':<10} | {'Balance':<10}")
    print("-" * 85)
    
    for i, N in enumerate(Ns):
        A_lower, A_main, A_upper, b, x, dx = assemble_system(N, L, k_func, q_func, u0, h, u_inf)
        u_num, diff_np, diff_th, A_sparse = solve_and_compare(A_lower, A_main, A_upper, b)
        
        u_ex = u_exact_func(x)
        err_inf = np.max(np.abs(u_num - u_ex))
        err_l2 = np.sqrt(dx * np.sum((u_num - u_ex)**2))
        residuo = np.linalg.norm(A_sparse.dot(u_num) - b)
        
        k_medio = 0.5 * (k_func(x[0]) + k_func(x[1]))
        flujo_entrada = -k_medio * (u_num[1] - u_num[0]) / dx - q_func(x[0]) * dx / 2
        flujo_salida = h * (u_num[-1] - u_inf)
        fuente_total = dx * (q_func(x[0])/2 + np.sum(q_func(x[1:-1])) + q_func(x[-1])/2)
        balance = abs(flujo_salida - flujo_entrada - fuente_total)
        
        errores_Linf.append(err_inf)
        errores_L2.append(err_l2)
        hs.append(dx)
        
        if i > 0:
            p = np.log(errores_Linf[i-1] / errores_Linf[i]) / np.log(hs[i-1] / hs[i])
            print(f"{N:<5} | {dx:<8.4f} | {err_inf:<12.4e} | {err_l2:<12.4e} | {p:<8.3f} | {residuo:<10.2e} | {balance:<10.2e}")
        else:
            print(f"{N:<5} | {dx:<8.4f} | {err_inf:<12.4e} | {err_l2:<12.4e} | {'-':<8} | {residuo:<10.2e} | {balance:<10.2e}")
    
    print(f"\n[Comparación solvers en N={N}]")
    print(f"  SciPy vs NumPy:   {diff_np:.2e}")
    print(f"  SciPy vs Thomas (Solver Propio): {diff_th:.2e}")
    
    # Guardar gráficas en la carpeta figures de la raíz
    ruta_actual = os.path.dirname(os.path.abspath(__file__))
    ruta_figuras = os.path.abspath(os.path.join(ruta_actual, '..', 'figures'))
    os.makedirs(ruta_figuras, exist_ok=True)
    
    plt.figure(figsize=(8, 5))
    plt.loglog(hs, errores_Linf, 'o-', label='Error L∞')
    plt.loglog(hs, errores_L2, 's-', label='Error L2')
    h_ref = np.array(hs)
    plt.loglog(h_ref, 1e-1 * h_ref**2, 'k--', label='Referencia O(h²)')
    plt.xlabel('Tamaño de malla (h)')
    plt.ylabel('Error')
    plt.title(f'Estudio de Convergencia - {nombre}')
    plt.legend()
    plt.grid(True, which="both", ls="--")
    plt.savefig(os.path.join(ruta_figuras, f'convergencia_{nombre.lower()}.png'), dpi=300, bbox_inches='tight')
    
    plt.figure(figsize=(8, 5))
    plt.plot(x, u_ex, 'k-', linewidth=2, label='Solución Exacta')
    plt.plot(x, u_num, 'ro--', label=f'Solución Numérica (N={N})')
    plt.xlabel('Posición x')
    plt.ylabel('Temperatura u(x)')
    plt.title(f'Perfil de Temperatura - {nombre}')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(ruta_figuras, f'perfil_{nombre.lower()}.png'), dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    ejecutar_caso("Manufacturado", 1.0, k_manufacturada, q_manufacturada, 1.0, 1.0, 9.0, exacta_manufacturada)
    ejecutar_caso("Fisico", 0.5, k_fisica, q_fisica, 60.0, 25.0, 25.0, exacta_fisica)
    plt.show()
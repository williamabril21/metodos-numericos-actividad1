import argparse
import csv
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(
    os.path.dirname(__file__), '..', 'src'
)))

from minipde.operators import assemble_system
from minipde.linear_solvers import solve_and_compare

from minipde.models.diffusion_stationary import (
    k_manufacturada,
    q_manufacturada,
    exacta_manufacturada,
    k_fisica,
    q_fisica,
    exacta_fisica
)


# ============================================================
# 1. EJECUCIÓN DEL CASO DE ESTUDIO
# ============================================================

def ejecutar_caso(nombre, L, k_func, q_func, u0, h,
                  u_inf, u_exact_func,
                  unidad_x="adim.", unidad_u="adim."):

    Ns = [21, 41, 81, 161]

    errores_Linf = []
    errores_L2 = []
    hs = []
    filas = []

    print("\n" + "=" * 95)
    print(f"CASO: {nombre.upper()}")
    print("=" * 95)

    print(
        f"{'N':<5} | {'h':<8} | "
        f"{'Error L_inf':<12} | {'Error L2':<12} | "
        f"{'Orden p':<8} | {'Residuo':<10} | "
        f"{'Balance':<10}"
    )

    print("-" * 85)

    # ========================================================
    # 2. REFINAMIENTOS DE MALLA
    # ========================================================

    for i, N in enumerate(Ns):

        A_lower, A_main, A_upper, b, x, dx = assemble_system(
            N, L, k_func, q_func, u0, h, u_inf
        )

        u_num, diff_np, diff_th, A_sparse = solve_and_compare(
            A_lower, A_main, A_upper, b
        )

        u_ex = u_exact_func(x)

        # Errores numéricos
        err_inf = np.max(np.abs(u_num - u_ex))

        err_l2 = np.sqrt(
            dx * np.sum((u_num - u_ex)**2)
        )

        # Residuo algebraico
        residuo = np.linalg.norm(
            A_sparse.dot(u_num) - b
        )

        # ====================================================
        # 3. BALANCE GLOBAL DE FLUJO Y FUENTE
        # ====================================================

        k_medio = 0.5 * (
            k_func(x[0]) + k_func(x[1])
        )

        flujo_entrada = (
            -k_medio * (u_num[1] - u_num[0]) / dx
            - q_func(x[0]) * dx / 2
        )

        flujo_salida = h * (u_num[-1] - u_inf)

        fuente_total = dx * (
            q_func(x[0]) / 2
            + sum(q_func(xi) for xi in x[1:-1])
            + q_func(x[-1]) / 2
        )

        balance = abs(
            flujo_salida - flujo_entrada - fuente_total
        )

        errores_Linf.append(err_inf)
        errores_L2.append(err_l2)
        hs.append(dx)

        # ====================================================
        # 4. ORDEN DE CONVERGENCIA OBSERVADO
        # ====================================================

        p = None
        p_l2 = None

        if i > 0:

            p = np.log(
                errores_Linf[i-1] / errores_Linf[i]
            ) / np.log(hs[i-1] / hs[i])

            p_l2 = np.log(
                errores_L2[i-1] / errores_L2[i]
            ) / np.log(hs[i-1] / hs[i])

            print(
                f"{N:<5} | {dx:<8.4f} | "
                f"{err_inf:<12.4e} | {err_l2:<12.4e} | "
                f"{p:<8.3f} | {residuo:<10.2e} | "
                f"{balance:<10.2e}"
            )

        else:

            print(
                f"{N:<5} | {dx:<8.4f} | "
                f"{err_inf:<12.4e} | {err_l2:<12.4e} | "
                f"{'-':<8} | {residuo:<10.2e} | "
                f"{balance:<10.2e}"
            )

        filas.append([
            N,
            dx,
            err_inf,
            err_l2,
            p,
            p_l2,
            residuo,
            balance,
            diff_np,
            diff_th
        ])

    # ========================================================
    # 5. COMPARACIÓN DE SOLVERS
    # ========================================================

    print(f"\n[Comparación solvers en N={N}]")

    print(f"SciPy vs NumPy: {diff_np:.2e}")

    print(f"SciPy vs Thomas: {diff_th:.2e}")

    # ========================================================
    # 6. GUARDADO AUTOMÁTICO DE TABLAS
    # ========================================================

    raiz = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    ruta_tablas = os.path.join(raiz, "tables")

    os.makedirs(ruta_tablas, exist_ok=True)

    archivo_csv = os.path.join(
        ruta_tablas,
        f"resultados_{nombre.lower()}.csv"
    )

    with open(
        archivo_csv, "w", newline="", encoding="utf-8"
    ) as archivo:

        writer = csv.writer(archivo)

        writer.writerow([
            "N",
            "dx",
            "error_Linf",
            "error_L2",
            "orden_Linf",
            "orden_L2",
            "residuo_L2",
            "defecto_balance",
            "dif_SciPy_NumPy",
            "dif_SciPy_Thomas"
        ])

        writer.writerows(filas)

    # ========================================================
    # 7. CREACIÓN DE LA CARPETA DE FIGURAS
    # ========================================================

    ruta_figuras = os.path.join(raiz, "figures")

    os.makedirs(ruta_figuras, exist_ok=True)

    # ========================================================
    # 8. GRÁFICA DE CONVERGENCIA
    # ========================================================

    plt.figure(figsize=(8, 5))

    plt.loglog(
        hs, errores_Linf, 'o-', label='Error L∞'
    )

    plt.loglog(
        hs, errores_L2, 's-', label='Error L2'
    )

    h_ref = np.array(hs)

    plt.loglog(
        h_ref,
        1e-1 * h_ref**2,
        'k--',
        label='Referencia O(h²)'
    )

    plt.xlabel(f'Tamaño de malla Δx [{unidad_x}]')

    if unidad_x != "adim.":

        plt.ylabel(
            f'Error (L∞: {unidad_u}; '
            f'L2: {unidad_u}·√{unidad_x})'
        )

    else:

        plt.ylabel('Error [adim.]')

    plt.title(f'Estudio de Convergencia - {nombre}')
    plt.legend()
    plt.grid(True, which="both", ls="--")

    plt.savefig(
        os.path.join(
            ruta_figuras,
            f'convergencia_{nombre.lower()}.png'
        ),
        dpi=300,
        bbox_inches='tight'
    )

    # ========================================================
    # 9. GRÁFICA DE LA SOLUCIÓN
    # ========================================================

    plt.figure(figsize=(8, 5))

    plt.plot(
        x, u_ex, 'k-',
        linewidth=2,
        label='Solución Exacta'
    )

    plt.plot(
        x, u_num, 'ro--',
        label=f'Solución Numérica (N={N})'
    )

    plt.xlabel(f'Posición x [{unidad_x}]')

    if unidad_u != "adim.":

        plt.ylabel(f'Temperatura u(x) [{unidad_u}]')

    else:

        plt.ylabel('Solución u(x) [adim.]')

    plt.title(f'Perfil de Temperatura - {nombre}')
    plt.legend()
    plt.grid(True)

    plt.savefig(
        os.path.join(
            ruta_figuras,
            f'perfil_{nombre.lower()}.png'
        ),
        dpi=300,
        bbox_inches='tight'
    )


# ============================================================
# 10. PROGRAMA PRINCIPAL
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Actividad 1 de MiniPDE"
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Mostrar las figuras además de guardarlas"
    )

    args = parser.parse_args()

    if not args.show:
        plt.switch_backend("Agg")

    # Caso manufacturado

    ejecutar_caso(
        "Manufacturado",
        1.0,
        k_manufacturada,
        q_manufacturada,
        1.0,
        1.0,
        9.0,
        exacta_manufacturada
    )

    # Caso físico

    ejecutar_caso(
        "Fisico",
        0.5,
        k_fisica,
        q_fisica,
        60.0,
        25.0,
        25.0,
        exacta_fisica,
        "m",
        "°C"
    )

    if args.show:
        plt.show()
    else:
        plt.close("all")
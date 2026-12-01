# MiniPDE - Actividad 1: Difusión estacionaria

## Información académica

- Autor: William Abril García
- Universidad Europea de Madrid
- Máster Universitario en Ingeniería Matemática y Computación
- Asignatura: Métodos Numéricos en Ecuaciones Diferenciales
- Curso: 2026-2027

## 1. Descripción del proyecto

Este proyecto resuelve un problema unidimensional de difusión
estacionaria con conductividad variable y condiciones de
contorno mixtas de Dirichlet y Robin.

Se utiliza una discretización conservativa mediante diferencias
finitas y balances de flujo en volúmenes de control.

La conductividad en las interfaces se calcula mediante
la media aritmética.

## 2. Objetivos

- Formular y discretizar el problema de difusión estacionaria.
- Construir un sistema algebraico tridiagonal.
- Resolver el sistema mediante SciPy, NumPy y Thomas.
- Verificar la implementación mediante una solución manufacturada.
- Resolver un caso físico con conductividad variable.
- Calcular el residuo algebraico y el balance global.
- Estimar el orden de convergencia observado.
- Generar automáticamente figuras y tablas.

## 3. Requisitos

- Python 3.14.10 (versión utilizada en las pruebas locales).
- NumPy.
- SciPy.
- Matplotlib.
- Pytest.
- Git.
- Visual Studio Code (editor utilizado).

## 4. Instalación

Clonar el repositorio:

```bash
git clone https://github.com/williamabril21/metodos-numericos-actividad1.git
cd metodos-numericos-actividad1
```

Crear el entorno virtual:

```powershell
python -m venv .venv
```

Activar el entorno virtual en Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Instalar las dependencias:

```powershell
python -m pip install -r requirements.txt
```

## 5. Ejecución de las pruebas

```powershell
python -m pytest -q
```

El proyecto contiene diez pruebas automatizadas:

1. Ensamblaje del sistema.
2. Condición de contorno Robin.
3. Solución manufacturada.
4. Longitud inválida.
5. Número de nodos inválido.
6. Conductividad negativa.
7. Fuente no finita.
8. Coeficiente Robin negativo.
9. Dimensiones incorrectas del sistema.
10. Pivote nulo en el algoritmo de Thomas.

Resultado obtenido en el entorno virtual:

10 passed

## 6. Ejecución del programa

```powershell
python examples/activity1_diffusion.py
```

Para visualizar las figuras en pantalla:

```powershell
python examples/activity1_diffusion.py --show
```

El programa genera automáticamente las figuras y las tablas
de resultados de ambos casos.

## 7. Organización del repositorio

```text
metodos-numericos-actividad1/
├── README.md
├── requirements.txt
├── pytest.ini
├── .gitignore
├── src/
│   └── minipde/
│       ├── __init__.py
│       ├── mesh.py
│       ├── boundary_conditions.py
│       ├── operators.py
│       ├── linear_solvers.py
│       └── models/
│           ├── __init__.py
│           └── diffusion_stationary.py
├── examples/
│   └── activity1_diffusion.py
├── tests/
│   └── test_diffusion_stationary.py
├── figures/
└── tables/
```

## 8. Estudio de convergencia

Se utilizan cuatro niveles de resolución:

- N = 21 nodos.
- N = 41 nodos.
- N = 81 nodos.
- N = 161 nodos.

Se calculan las normas de error L infinito y L2,
el orden observado, el residuo algebraico y el
defecto del balance global.

## 9. Resultados

Resultados para N = 161:

| Indicador | Manufacturado | Físico |
|---|---:|---:|
| Error L infinito | 7.9958e-06 | 6.7137e-06 |
| Error L2 | 5.0258e-06 | 3.0588e-06 |
| Orden observado | 2.000 | 2.000 |
| Residuo algebraico | 6.51e-15 | 5.47e-12 |
| Balance global | 1.05e-13 | 7.74e-09 |
| Diferencia SciPy-Thomas | 1.79e-13 | 4.82e-12 |

Los resultados muestran una convergencia de segundo orden
para los dos casos estudiados.

Las diferencias entre los métodos de resolución son pequeñas
y los defectos del balance global son cercanos a cero.

## 10. Archivos generados

### Figuras

- figures/convergencia_manufacturado.png
- figures/convergencia_fisico.png
- figures/perfil_manufacturado.png
- figures/perfil_fisico.png

### Tablas

- tables/resultados_manufacturado.csv
- tables/resultados_fisico.csv

## 11. Limitaciones

- Modelo unidimensional y estacionario.
- Malla uniforme.
- Conductividad positiva.
- Condiciones de contorno de Dirichlet y Robin.
- No se consideran fenómenos dependientes del tiempo.

## 12. Uso de inteligencia artificial

Se utilizó ChatGPT como herramienta de apoyo para la explicación
matemática, revisión del código, incorporación de validaciones,
ampliación de pruebas automatizadas y documentación del proyecto.

Las modificaciones se comprobaron mediante la ejecución de
las diez pruebas automatizadas, la comparación de los métodos
de resolución y el estudio numérico de convergencia.

## 13. Repositorio

https://github.com/williamabril21/metodos-numericos-actividad1

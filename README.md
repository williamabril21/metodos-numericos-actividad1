# MiniPDE - Actividad 1: Difusión Estacionaria

Este repositorio contiene la solución a la Actividad 1 de Métodos Numéricos en Ecuaciones Diferenciales. El proyecto resuelve un problema unidimensional de difusión estacionaria con conductividad variable mediante el método de diferencias finitas y volúmenes de control.

## Características del Proyecto
- Solución de un caso manufacturado para verificación.
- Solución de un caso físico (barra metálica con generación de calor).
- Estudio de convergencia con 4 mallas (21, 41, 81 y 161 nodos).
- Verificación de residuo algebraico y balance global de energía.
- Pruebas automatizadas (tests) para validar el ensamblaje y las condiciones de frontera.

## Requisitos e Instalación
Para ejecutar este proyecto, asegúrate de tener Python instalado. Luego, instala las dependencias necesarias:
```bash
pip install -r requirements.txt
python examples/activity1_diffusion.py
pytest -q
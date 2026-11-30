import numpy as np

def k_manufacturada(x): return 1.0 + x
def q_manufacturada(x): return -(4.0 * x + 3.0)
def exacta_manufacturada(x): return x**2 + x + 1.0

def k_fisica(x): return 150 + 100*x
def q_fisica(x): return 5000 + 0*x
def exacta_fisica(x):
    z = np.log(4 / 3)
    C1 = (2250 - 1875*z) / (1 + z/4)
    return 60 - 50*x + (C1 + 7500)/100 * np.log1p(100*x/150)
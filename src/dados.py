"""Conjuntos de dados do enunciado (copiados do notebook guia)."""

import numpy as np

# Dataset D: avaliação imobiliária (N=6, d=2) — x1 = área, x2 = idade
X_data = np.array([
    [5.0, 30.0],
    [7.0, 38.0],
    [9.0, 40.0],
    [3.5, 19.0],
    [8.0, 15.0],
    [2.0, 35.0],
], dtype=np.float64)
y_prices = np.array([2.5, 3.8, 4.2, 1.9, 4.5, 1.2], dtype=np.float64)
c_labels = np.array([0, 0, 1, 0, 1, 0], dtype=np.int64)
x_novo = np.array([6.0, 20.0], dtype=np.float64)

# Matriz-toy A e y_A (Questão 3)
A_mat = np.array([
    [1.0, 1.0],
    [0.0, 1.0],
    [1.0, 0.0],
], dtype=np.float64)
y_A = np.array([4.0, 1.0, 1.0], dtype=np.float64)

# Matriz-toy B e y_B (Questão 4) — x3 = x1 + x2
B_mat = np.array([
    [2.0, 1.0, 3.0],
    [0.0, 2.0, 2.0],
    [1.0, 0.0, 1.0],
], dtype=np.float64)
y_B = np.array([5.0, 2.0, 1.0], dtype=np.float64)

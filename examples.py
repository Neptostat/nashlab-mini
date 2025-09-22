import numpy as np
from nash import pure_nash, mixed_2x2, fictitious_play

A = np.array([[-1, -3],[0, -2]])
B = np.array([[-1, 0],[-3, -2]])
print("Pure NE (PD):", pure_nash(A, B))

A = np.array([[1, -1],[-1, 1]])
B = -A.copy()
print("2x2 solution (MP):", mixed_2x2(A, B))

A = np.array([[0, -1, 1],[1, 0, -1],[-1, 1, 0]], dtype=float)
B = -A
x, y = fictitious_play(A, B)
print("Fictitious play (RPS) ≈", x, y)

"""Memoria asociativa bipolar con actualización asincrónica."""
import numpy as np

PATRONES = {
    'A': ['01110','10001','11111','10001','10001'],
    'B': ['11110','10001','11110','10001','11110'],
}

def patron(letra):
    return np.array([int(c)*2-1 for fila in PATRONES[letra] for c in fila])

class Hopfield:
    def __init__(self, patrones):
        p = np.asarray(patrones, dtype=float)
        self.w = p.T @ p / p.shape[1]
        np.fill_diagonal(self.w, 0)

    def energia(self, estado):
        return float(-0.5 * estado @ self.w @ estado)

    def recuperar(self, entrada, max_iter=50):
        """Devuelve estados por barrido y si alcanzó un punto fijo."""
        s = np.array(entrada, dtype=int).copy()
        historial = [s.copy()]
        for _ in range(max_iter):
            previo = s.copy()
            for i in range(len(s)):
                h = self.w[i] @ s
                if h > 1e-12: s[i] = 1
                elif h < -1e-12: s[i] = -1
            historial.append(s.copy())
            if np.array_equal(previo, s):
                return historial, True
        return historial, False

def distorsionar(p, cantidad, rng):
    s = p.copy()
    s[rng.choice(len(s), cantidad, replace=False)] *= -1
    return s

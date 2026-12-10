"""Mapa autoorganizado bidimensional con vecindad gaussiana."""
import numpy as np

def datos(seed=42):
    rng = np.random.default_rng(seed)
    centros = np.array([[.20,.20],[.78,.24],[.50,.78]])
    x = np.vstack([rng.normal(c,.055,(60,2)) for c in centros])
    return np.clip(x,0,1), np.repeat(np.arange(3),60)

class SOM:
    def __init__(self, filas=3, columnas=3, seed=42):
        self.rng = np.random.default_rng(seed)
        self.pos = np.indices((filas,columnas)).reshape(2,-1).T
        self.w = self.rng.random((filas*columnas,2))
        self.forma = (filas,columnas)

    def ganadora(self, x):
        return int(np.argmin(np.sum((self.w-x)**2,axis=1)))

    def entrenar(self, x, epocas=80, alfa=.5, sigma=1.5):
        """Aprendizaje en línea, sin etiquetas, con decaimiento exponencial."""
        errores = []
        for e in range(epocas):
            t = e / max(epocas-1,1)
            a = alfa * (.05/alfa)**t
            r = sigma * (.3/sigma)**t
            for i in self.rng.permutation(len(x)):
                v = x[i]; b = self.ganadora(v)
                d2 = np.sum((self.pos-self.pos[b])**2,axis=1)
                h = np.exp(-d2/(2*r*r))
                self.w += a*h[:,None]*(v-self.w)
            errores.append(self.error(x))
        return errores

    def asignar(self,x):
        return np.array([self.ganadora(v) for v in x])

    def error(self,x):
        return float(np.mean(np.linalg.norm(x-self.w[self.asignar(x)],axis=1)))

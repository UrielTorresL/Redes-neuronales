# Redes neuronales: Hopfield y Kohonen
TESI · Ingeniería en Sistemas Computacionales · Unidad 4 · Tercer parcial

## Objetivo
Recuperar patrones A y B de 5 × 5 con memoria asociativa y organizar 180 puntos sintéticos mediante un SOM 3 × 3. Implementación desde cero con NumPy; Matplotlib genera las evidencias.

## Instalación en Visual Studio Code (Windows)
1. Instalar Python 3.11 o 3.12 y VS Code con extensión Python.
2. Descomprimir y abrir esta carpeta con Archivo > Abrir carpeta.
3. Abrir terminal PowerShell y ejecutar:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Si se instaló Python 3.11, sustituir `-3.12` por `-3.11`. Seleccionar `.venv` en Python: Select Interpreter. No es necesario activar el entorno. En Linux/macOS usar `python3 -m venv .venv` y `.venv/bin/python`.

## Demostración
```powershell
.\.venv\Scripts\python.exe main.py --modo hopfield --letra A --ruido 4 --mostrar
.\.venv\Scripts\python.exe main.py --modo hopfield --letra B --ruido 8 --mostrar
.\.venv\Scripts\python.exe main.py --modo hopfield --letra A --patron 0111010001111111000110001 --mostrar
.\.venv\Scripts\python.exe main.py --modo som --mostrar
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
Cerrar cada ventana gráfica para continuar. En el modo Hopfield, `--patron` acepta exactamente 25 bits por filas; `--letra` indica el objetivo de referencia, no se utiliza para recuperar el estado. `--ruido` cambia de 0 a 25 bits distintos; la entrada manual tiene prioridad. Cada barrido se imprime como una matriz de # y . y su energía. El modo completo ejecuta A y B con cuatro bits alterados, 100 ensayos por letra y nivel de ruido y SOM. Las imágenes se sobrescriben al repetir una demostración; conservar una copia si se requiere comparar.

## Diseño
- `hopfield.py`: patrones, regla de Hebb normalizada, diagonal nula, recuperación asincrónica y energía.
- `kohonen.py`: datos sintéticos, BMU euclidiana, vecindad gaussiana y entrenamiento de 80 épocas; las etiquetas sintéticas solo se usan para evaluar y colorear.
- `main.py`: interfaz de línea de comandos, gráficas y exportación de resultados.
- `tests/test_redes.py`: pruebas de simetría, diagonal nula, recuperación, energía y reducción del error SOM.
- `resultados/`: evidencia de ejecución, JSON, CSV y PNG.

## Resultados de referencia
A y B con cuatro bits de ruido (semilla 42) recuperadas en dos barridos, incluyendo confirmación del punto fijo; energía −5.28 → −14.88. SOM: error 0.189759 → 0.052658; 6 de 9 neuronas activas, pureza descriptiva 1.0 sobre los datos de entrenamiento. No implica generalización ni recuperación garantizada. Véase `ruido.csv` para fallos con ruido mayor.

## Publicación en GitHub
Crear un repositorio vacío desde GitHub; en la carpeta ejecutar `git init`, `git add .`, `git commit -m "Implementación y pruebas de Hopfield y SOM"`, `git branch -M main`, `git remote add origin URL_DEL_REPOSITORIO` y `git push -u origin main`. Sustituir URL por la dirección propia. No publicar nombres o firmas sin autorización.

## Referencias
Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. PNAS, 79(8), 2554–2558. https://doi.org/10.1073/pnas.79.8.2554

Kohonen, T. (1982). Self-organized formation of topologically correct feature maps. Biological Cybernetics, 43, 59–69. https://doi.org/10.1007/BF00337288

OpenAI. (2026). ChatGPT (9 de diciembre) [Modelo de lenguaje]. https://chatgpt.com/ — asistencia en elaboración del código y documentación.

# NumberIA-cpp

Vision Transformer (ViT) para reconocer dígitos MNIST, escrito **desde cero en C++**: sin PyTorch, sin librerías de álgebra lineal. Forward, backward y optimizador (Adam) están implementados a mano en un único header.

## Características

- Embedding de patches 3x3 con proyección lineal + embedding posicional aprendido
- Multi-Head Attention (2 cabezas) con backward manual
- Feed-Forward Network con activación GELU
- Layer Normalization previa a cada sub-bloque (*pre-norm*) y conexiones residuales
- Clasificación por promedio de patches + capa lineal + Softmax con Cross-Entropy
- Optimizador Adam con corrección de sesgo
- Todo en `src/model.h`, sin dependencias externas para entrenar

## Arquitectura

Cada imagen de 28x28 se rellena con 1 px de borde (30x30) y se divide en una grilla de 10x10 = **100 patches** de 3x3 píxeles (9 valores por patch).

```
imagen 28x28
   │  padding 1px → 30x30
   ▼
100 patches de 9 valores
   │  Embedding: proyección lineal 9 → 32 + posicional
   ▼
N = 100 vectores de dimensión 32
   │
   ├─ TransformerBlock × 2
   │     x → LayerNorm → Multi-Head Attention → (+ x)
   │       → LayerNorm → FFN (32 → 128 → 32, GELU) → (+)
   ▼
LayerNorm final
   │  promedio sobre los 100 patches
   ▼
Linear 32 → 10  →  Softmax  →  probabilidades por dígito
```

### Hiperparámetros (`src/model.h`)

| Constante      | Valor | Significado                          |
|----------------|-------|--------------------------------------|
| `num_patches`  | 100   | patches por imagen (grilla 10x10)    |
| `patch_dim`    | 9     | píxeles por patch (3x3)              |
| `dim_model`    | 32    | dimensión de los embeddings          |
| `num_heads`    | 2     | cabezas de atención (`dim_head` = 16)|
| `num_classes`  | 10    | dígitos 0-9                          |
| `seed`         | 42    | semilla del generador aleatorio      |

La FFN expande a `4 * dim_model`. Adam usa `lr = 1e-3`, `beta1 = 0.9`, `beta2 = 0.999`, `epsilon = 1e-8`.

## Matemática implementada

**Embedding** (por patch $i$, con $X_{ik}$ los 9 píxeles):

$$\boxed{Z_{ij} = \sum_{k=0}^{8} X_{ik}\, W_{kj} + b_j + E^{pos}_{ij}}$$

**Atención multi-cabeza:**

$$\boxed{\text{MHA}(X) = \Big[\ \text{softmax}\!\Big(\tfrac{Q_m K_m^{\top}}{\sqrt{d_h}}\Big)V_m\ \Big]_{m=0}^{h-1} W_O}$$

**FFN:**

$$\boxed{\text{FFN}(X) = \text{GELU}(X W_1 + b_1)\, W_2 + b_2}$$

**Layer Normalization** (por patch):

$$\boxed{y_{ij} = \gamma_j\, \frac{x_{ij} - \mu_i}{\sqrt{\sigma_i^2 + \varepsilon}} + \beta_j}$$

**Pérdida** (Softmax + Cross-Entropy, y su gradiente sobre los logits):

$$\boxed{L = -\log y_c, \qquad \frac{\partial L}{\partial x_i} = y_i - \mathbb{1}[i = c]}$$

**Adam:**

$$\boxed{\theta_t = \theta_{t-1} - \alpha\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}}$$

Todos los `backward` se derivaron a mano. Los gradientes se acumulan en cada capa y se promedian por el tamaño del batch.

## Estructura del repo

```
NumberIA-cpp/
├── dataset/
│   ├── convert-images-to-data.py   # convierte mnist.ndjson → mnist-converted.bin
│   ├── mnist-converted.bin         # dataset ya convertido (Git LFS)
│   └── weights.bin                 # pesos entrenados (Git LFS)
├── src/
│   ├── model.h                     # el modelo completo (ViT + Adam)
│   ├── setup.cpp                   # carga de datos y entrenamiento
│   └── window.cpp                  # <!-- COMPLETAR: qué hace window.cpp -->
├── .gitattributes
├── .gitignore
├── LICENSE
└── README.md
```

## Requisitos

- Compilador C++17 (`g++` o `clang++`)
- [Git LFS](https://git-lfs.com) para descargar los `.bin` (en Arch: `sudo pacman -S git-lfs`)
- Para regenerar el dataset: Python 3 con `pandas`, `opencv-python` y `requests`

## Instalación

```bash
git lfs install
git clone https://github.com/leandrogallo-dev/NumberIA-cpp.git
cd NumberIA-cpp
```

Si clonaste sin LFS y los `.bin` pesan unos pocos bytes (son punteros), ejecutá `git lfs pull`.

## Compilar y ejecutar

### Entrenamiento

```bash
g++ -O3 -march=native -std=c++17 src/setup.cpp -o setup
./setup
```

Ejecutalo desde la raíz del repo para que encuentre `dataset/mnist-converted.bin`. Por cada época imprime el loss promedio.

Para entrenar más rápido, `-ffast-math` ayuda bastante, a costa de algo de precisión numérica.

### Ventana / interfaz

```bash
# COMPLETAR: comando de compilación de window.cpp y librerías necesarias
g++ -O3 -std=c++17 src/window.cpp -o window
./window
```

## Dataset

`dataset/mnist-converted.bin` ya viene incluido. Para regenerarlo hace falta `dataset/mnist.ndjson` (imágenes por URL con su label en `annotations`):

```bash
pip install pandas opencv-python requests
python dataset/convert-images-to-data.py
```

El script descarga las imágenes en paralelo, las pasa a 28x28 en escala de grises, las rellena con 1 px de borde y las parte en 100 patches de 3x3.

### Formato del `.bin`

Registros consecutivos, uno por imagen:

| Contenido | Tipo          | Tamaño               |
|-----------|---------------|----------------------|
| label     | `uint8`       | 1 byte               |
| patches   | `float32` × 900 | 3600 bytes (valores en [0, 1], píxel / 255) |

Cada registro ocupa 3601 bytes.

## Notas

- **Extensión de VSCode**: `Comment Formula` para visualizar las formulas matematicas.
- **Un solo `.cpp`:** `model.h` define todo dentro del header y usa `using namespace std`. Incluilo desde un único archivo fuente.
- **Reproducibilidad:** hay un generador global con semilla fija (`42`), así que dos corridas con los mismos datos dan los mismos resultados.
- **Git LFS:** los `.bin` se descargan por LFS. La cuenta gratuita de GitHub limita el ancho de banda de LFS a 1 GB por mes, y `mnist-converted.bin` pesa unos 240 MB. Si ves un error de cuota, regeneralo con el script de arriba.

## Licencia

Ver [LICENSE](LICENSE).

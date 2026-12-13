#pragma once
#include <iostream>
#include <vector>
#include <random>
#include <cmath>     // expf, logf, sqrtf
#include <algorithm> // fill, max

#include <fstream>

using namespace std;

constexpr int num_patches   = 100;                   // cantidad de patches totales patches = {1,2,3,4,5,6, ... ,31,32,33,34,35,36}
constexpr int patch_dim     = 9;                     // seperacion por patchets -> patch[0] = {1,2,3,7,8,9,13,14,15}
constexpr int dim_model     = 32;                    // dimension del modelo, define cuantos nros de float usa la red neuronal
constexpr float scalar      = 1.0f / dim_model;      // normalizartion scalar 
constexpr float inv_N       = 1.0f / num_patches;    // constante VisionTransformer
constexpr int num_heads     = 2;                     // numero de "splits" de Q en multiHeadAtenttion
constexpr int dim_head      = dim_model / num_heads; // dimecion de cabezas
constexpr unsigned int seed = 42;                    // randiom seed

static_assert(dim_model % num_heads == 0, "dim_model debe ser divisible por num_heads");
inline mt19937 gen{seed}; // generador global

struct Embedding {
    // W_proj = Projection Weights -> de los 9 pixeles de la matriz a vectores de dimension dim_model
    // b_proj = Projection Bias -> vector de tamaño d_model que se suma al resultado de la multiplicación lineal para darle un desplazamiento base a cada dimensión
    // pos_emb = Positional Embedding -> matriz de tamaño [100 × d_model]donde cada fila pos_emb[i] guarda un vector que identifica la coordenada espacial del parche i en la grilla de 10 x 10
    vector<float> W_proj, b_proj, pos_emb;    // (forward)
    vector<float> dW_proj, db_proj, dpos_emb; // gradientes (backward)                         

    const float* x_cache = nullptr; // cache del input

    Embedding() {
        W_proj.resize(patch_dim * dim_model);
        b_proj.assign(dim_model, 0.0f);
        pos_emb.resize(num_patches * dim_model);

        dW_proj.assign(W_proj.size(), 0.0f);
        db_proj.assign(dim_model, 0.0f);
        dpos_emb.assign(pos_emb.size(), 0.0f);

        normal_distribution<float> dist{0.0f, 0.05f};

        for (float& w : W_proj) w = dist(gen);
        for (float& p : pos_emb) p = dist(gen);
    }

    void forward(const float* x, vector<float>& output) { // $$\boxed{Z_{ij} = \underbrace{\sum_{k=0}^{8} X_{ik}\, W_{kj}}_{\text{(1) mezcla de pixeles}} \;+\; \underbrace{b_j}_{\text{(2) bias}} \;+\; \underbrace{E^{pos}_{ij}}_{\text{(3) posicion}}}$$
        // E^pos = embedding posicional
        
        x_cache = x;

        output.resize(dim_model * num_patches);
        
        for (int i = 0; i < num_patches; i++) {
            float* o = &output[i * dim_model];
            // arrancar con bias + posicional
            for (int j = 0; j < dim_model; j++)
                o[j] = b_proj[j] + pos_emb[i * dim_model + j];

            // acumular x * W (orden k-j: accede a W y out de forma contigua)
            for (int k = 0; k < patch_dim; k++) {
                float xv = x[i * patch_dim + k]; //
                const float* w = &W_proj[k * dim_model];
                for (int j = 0; j < dim_model; j++)
                    o[j] += xv * w[j];
            }
        }
    }

    vector<float> backward(const vector<float>& grad_out) { // Backward (dado $G = \frac{\partial L}{\partial Z} \in \mathbb{R}^{N \times d}$): $$\boxed{\frac{\partial L}{\partial W} = X^{\top} G, \qquad \frac{\partial L}{\partial b_j} = \sum_{i=1}^{N} G_{ij}, \qquad \frac{\partial L}{\partial E^{pos}} = G}$$
        for (int i = 0; i < num_patches; i++) {
            const float* g = &grad_out[i * dim_model];

            for (int j = 0; j < dim_model; j++) {
                db_proj[j] += g[j];
                dpos_emb[i * dim_model + j] += g[j];
            }
            for (int k = 0; k < patch_dim; k++) {
                float xv = x_cache[i * patch_dim + k];
                float* dw = &dW_proj[k * dim_model];
                for (int j = 0; j < dim_model; j++)
                    dw[j] += xv * g[j];
            }
        }
        return grad_out;
    }

    void zero_grad() { // reset gradients
        fill(dW_proj.begin(), dW_proj.end(), 0.0f);
        fill(db_proj.begin(), db_proj.end(), 0.0f);
        fill(dpos_emb.begin(), dpos_emb.end(), 0.0f);
    }
};

struct Softmax {
    vector<float> y_cache;
    float exp_sum = 0.0f; // cache
    float M = 0.0f;       // cache

    Softmax() {}

    void forward(const vector<float>& x, vector<float>& output) { // $$\boxed{\text{Softmax}(x)_i = \frac{e^{x_i - M}}{\sum_{j=1}^{K} e^{x_j - M}}}\\  \quad \text{donde } M = \max_{k} (x_k)$$
        int n = x.size();
        if (n == 0) return;
        output.resize(n);
        
        M = x[0];
        for (int i = 1; i < n; ++i)
            M = max(M, x[i]);

        exp_sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            output[i] = expf(x[i] - M);
            exp_sum += output[i];
        }

        float inv_sum = 1.0f / exp_sum;
        for (int i = 0; i < n; ++i)
            output[i] *= inv_sum;
        
        y_cache = output;
    }

    void backward(vector<float>& grad_in, int label, float scale = 1.0f) { // $y = \text{softmax}(x)$ y $g = \frac{\partial L}{\partial y}$, $$\boxed{\frac{\partial L}{\partial x_i} = y_i\left(g_i - \sum_{j} g_j\, y_j\right)}$$

        // backward con crossentropy, con gradiente: $$\boxed{\frac{\partial L}{\partial x_i} = y_i - \mathbb{1}[i = c]}$$
        
        grad_in = y_cache;
        grad_in[label] -= 1.0f;
        for (float& g : grad_in) g *= scale;
    }

    float crossEntropyLoss(const vector<float>& x, int label) { // $$\boxed{Label = -\log y_c = -x_c + M + \log\sum_{j} e^{x_j - M}}$$
        return -x[label] + M + logf(exp_sum);
    }
};

struct MultiHeadAtenttion {
    // Matrix Operations
    static void matrixMultAB(const float* A, const float* B, float* C, int m, int k, int n) {
        fill(C, C + m * n, 0.0f);
        for (int i = 0; i < m; i++)
            for (int t = 0; t < k; t++) {
                float a = A[i * k + t];
                for (int j = 0; j < n; j++)
                    C[i * n + j] += a * B[t * n + j];
            }
    }
    static void matrixMultAtB(const float* A, const float* B, float* C, int m, int k, int n) {
        for (int i = 0; i < m; i++)
            for (int a = 0; a < k; a++) {
                float x = A[i * k + a];
                for (int b = 0; b < n; b++)
                    C[a * n + b] += x * B[i * n + b];
            }
    }
    static void matrixMultABt(const float* A, const float* B, float* C, int m, int n, int k) {
        for (int i = 0; i < m; i++)
            for (int a = 0; a < k; a++) {
                float s = 0.0f;
                for (int b = 0; b < n; b++)
                    s += A[i * n + b] * B[a * n + b];
                C[i * k + a] += s;
            }
    }
    static void matrixSoftmax(float* a, float& mx) {
        float sum = 0.0f;
        for (int j = 0; j < num_patches; j++) { a[j] = expf(a[j] - mx); sum += a[j]; }
        float inv = 1.0f / sum;
        for (int j = 0; j < num_patches; j++) a[j] *= inv;
    }
    static void attentionRow(float* a, float& scale, int off, vector<float>& Q, vector<float>& K, int& i) {
        float mx = -1e30f;
        for (int j = 0; j < num_patches; j++) { // score(i,j) = Q_i . K_j * scale
            float s = 0.0f;
            for (int t = 0; t < dim_head; t++)
                s += Q[i * dim_model + off + t] * K[j * dim_model + off + t];
            a[j] = s * scale;
            mx = max(mx, a[j]);
        }

        matrixSoftmax(a, mx);
    }

    vector<float> Q, K, V, A, concat, G; // [N * d_model], atención: [n_heads * N * N], concat: [N * d_model]
    vector<float> Wq, Wk, Wv, Wo;
    vector<float> dWq, dWk, dWv, dWo; // gradients

    const float* x_cache = nullptr;

    MultiHeadAtenttion() {   
        normal_distribution<float> dist{0.0f, 0.05f};
        for (auto* W : {&Wq, &Wk, &Wv, &Wo}) {
            W->resize(dim_model * dim_model);
            for (float& w : *W) w = dist(gen);
        }
        dWq.assign(dim_model * dim_model, 0); dWk = dWv = dWo = dWq;
    }

    void forward(const float* x, vector<float>& output) {
        /*
            Dimensiones $X \in \mathbb{R}^{N \times d}$: la salida del embedding ($N = 100$ patches, $d$ = dim_model).
            $h$ cabezas, cada una de tamaño $d_h = d/h$. $W_Q, W_K, W_V, W_O \in \mathbb{R}^{d \times d}$.
            - Proyecciones a Q, K y V: 
                $$\bullet\ Q = X W_Q, \qquad \bullet\ K = X W_K, \qquad \bullet\ V = X W_V$$

            
                - Formula: $$\boxed{\text{MHA}(X) = \Big[\ \text{softmax}\!\Big(\tfrac{Q_m K_m^{\top}}{\sqrt{d_h}}\Big)V_m\ \Big]_{m=0}^{h-1} W_O}$$
        */

        x_cache = x;
        Q.resize(num_patches * dim_model); 
        K.resize(num_patches * dim_model);
        V.resize(num_patches * dim_model);
        matrixMultAB(x, Wq.data(), Q.data(), num_patches, dim_model, dim_model);
        matrixMultAB(x, Wk.data(), K.data(), num_patches, dim_model, dim_model);
        matrixMultAB(x, Wv.data(), V.data(), num_patches, dim_model, dim_model);

        A.assign(num_heads * num_patches * num_patches, 0.0f); // init
        concat.assign(num_patches * dim_model, 0.0f); // init
        float scale = 1.0f / sqrtf((float)dim_head);

        for (int h = 0; h < num_heads; h++) {
            int off = h * dim_head;                        // primera columna de esta cabeza
            for (int i = 0; i < num_patches; i++) {
                float* a = &A[(h * num_patches + i) * num_patches];          // fila i de la atención de la cabeza h

                attentionRow(a, scale, off, Q, K, i);

                for (int j = 0; j < num_patches; j++)              // salida = sum_j a_ij * V_j
                    for (int t = 0; t < dim_head; t++)
                        concat[i * dim_model + off + t] += a[j] * V[j * dim_model + off + t];
            }
        }

        output.resize(num_patches * dim_model);
        matrixMultAB(concat.data(), Wo.data(), output.data(), num_patches, dim_model, dim_model);
    }

    vector<float> backward(const vector<float>& G) {
        /*
        Fórmulas del backward (medio que me mato el backwars (gemini))

        Dado $$O = Concat$$, $G = \frac{\partial L}{\partial \text{out}} = \frac{\partial L}{\partial \text{MHA}(X)} \in \mathbb{R}^{N \times d} \in \mathbb{R}^{N \times d}$: $$\boxed{dW_O = O^{\top} G, \qquad dO = G\, W_O^{\top}}$$


        Por cada cabeza, con $O_m = A_m V_m$ y $dO_m$ la porción de columnas de $\frac{\partial L}{\partial \text{concat}}$: $$\boxed{dA_m = dO_m V_m^{\top}, \qquad dV_m = A_m^{\top}\, dO_m}$$

        
        Softmax por fila (la misma fórmula que ya conocés, aplicada a cada fila $i$ de $A_m$): $$\boxed{dS_{ij} = A_{ij}\left(dA_{ij} - \sum_{l} dA_{il}\, A_{il}\right)}$$

        
        Y como $S = \frac{Q_m K_m^{\top}}{\sqrt{d_h}}$: $$\boxed{dQ_m = \frac{1}{\sqrt{d_h}}\, dS\; K_m, \qquad dK_m = \frac{1}{\sqrt{d_h}}\, dS^{\top} Q_m}$$

        
        Por último, los pesos y la entrada: $$\boxed{dW_Q = X^{\top} dQ,\quad dW_K = X^{\top} dK,\quad dW_V = X^{\top} dV,\quad dX = dQ\,W_Q^{\top} + dK\,W_K^{\top} + dV\,W_V^{\top}}$$
        */

    
        const int N = num_patches, d = dim_model;
        const float scale = 1.0f / sqrtf((float)dim_head);

        // Paso 1: out = concat * Wo
        //   dWo = concat^T * G        dO = G * Wo^T
        vector<float> dO(N * d, 0.0f);
        matrixMultAtB(concat.data(), G.data(), dWo.data(), N, d, d);
        matrixMultABt(G.data(), Wo.data(), dO.data(), N, d, d);

        vector<float> dQ(N * d, 0.0f), dK(N * d, 0.0f), dV(N * d, 0.0f);
        vector<float> dA(N);                          // fila temporal de dA

        for (int h = 0; h < num_heads; h++) {
            int off = h * dim_head;

            for (int i = 0; i < N; i++) {
                const float* a  = &A[(h * N + i) * N];     // fila i de la atención
                const float* dOi = &dO[i * d + off];       // fila i de dO (esta cabeza)

                // Paso 2: dA_ij = dO_i . V_j   y   r = sum_j dA_ij * A_ij
                float r = 0.0f;
                for (int j = 0; j < N; j++) {
                    float s = 0.0f;
                    for (int t = 0; t < dim_head; t++)
                        s += dOi[t] * V[j * d + off + t];
                    dA[j] = s;
                    r += s * a[j];
                }

                for (int j = 0; j < N; j++) {
                    // dV_j += A_ij * dO_i
                    for (int t = 0; t < dim_head; t++)
                        dV[j * d + off + t] += a[j] * dOi[t];

                    // Paso 3: softmax por fila (con el escalado ya incluido)
                    float ds = a[j] * (dA[j] - r) * scale;

                    // Paso 4: dQ_i += ds * K_j     dK_j += ds * Q_i
                    for (int t = 0; t < dim_head; t++) {
                        dQ[i * d + off + t] += ds * K[j * d + off + t];
                        dK[j * d + off + t] += ds * Q[i * d + off + t];
                    }
                }
            }
        }

        // Paso 5: dWq = X^T dQ, dWk = X^T dK, dWv = X^T dV
        matrixMultAtB(x_cache, dQ.data(), dWq.data(), N, d, d);
        matrixMultAtB(x_cache, dK.data(), dWk.data(), N, d, d);
        matrixMultAtB(x_cache, dV.data(), dWv.data(), N, d, d);

        // dX = dQ Wq^T + dK Wk^T + dV Wv^T
        vector<float> dX(N * d, 0.0f);
        matrixMultABt(dQ.data(), Wq.data(), dX.data(), N, d, d);
        matrixMultABt(dK.data(), Wk.data(), dX.data(), N, d, d);
        matrixMultABt(dV.data(), Wv.data(), dX.data(), N, d, d);

        return dX;
    }

    void zero_grad() {
        fill(dWq.begin(), dWq.end(), 0.0f);
        fill(dWk.begin(), dWk.end(), 0.0f);
        fill(dWv.begin(), dWv.end(), 0.0f);
        fill(dWo.begin(), dWo.end(), 0.0f);
    }
};

struct GELU {
    vector<float> z_cache;

    GELU() {}

    static float cdf(float x) { return 0.5f * (1.0f + erff(x * 0.70710678f)); }

    
    void forward(const vector<float>& z, vector<float>& h) { // $$\boxed{\text{GELU}(x) \approx \frac{x}{2}\left(1 + \tanh\!\Big(\sqrt{\tfrac{2}{\pi}}\,\big(x + 0.044715\,x^{3}\big)\Big)\right)}$$
        z_cache = z;
        h.resize(z.size());
        for (size_t i = 0; i < z.size(); ++i) h[i] = z[i] * cdf(z[i]);
    }

    // d_out: gradiente que llega desde la capa siguiente
    // d_x: gradiente de salida hacia la capa anterior
    void backward(const vector<float>& dh, vector<float>& dz) {
        /*
            $$u = \sqrt{\tfrac{2}{\pi}}\,\big(x + 0.044715\,x^{3}\big), \qquad t = \tanh(u)$$
           
           
            $$\boxed{\text{GELU}'(x) = \frac{1}{2}(1 + t) + \frac{x}{2}\,(1 - t^{2})\,\sqrt{\tfrac{2}{\pi}}\,\big(1 + 3 \cdot 0.044715\,x^{2}\big)}$$
        */
        
        dz.resize(dh.size());
        for (size_t i = 0; i < dh.size(); ++i) {
            float x = z_cache[i];
            float pdf = 0.39894228f * expf(-0.5f * x * x);
            dz[i] = dh[i] * (cdf(x) + x * pdf);      // GELU'(x) = Phi(x) + x*phi(x)
        }
    
    }

};

struct Linear {
    int dim_in;
    int dim_out;
    vector<float> W, b;
    vector<float> dW, db; // derivadas parciales

    const float* x_cache = nullptr;
    int rows_cache = 0;

    Linear(int dim_in, int dim_out) : dim_in(dim_in), dim_out(dim_out) {
        W.resize(dim_in * dim_out);
        b.assign(dim_out, 0.0f);
        dW.assign(dim_in * dim_out, 0.0f);
        db.assign(dim_out, 0.0f);

        normal_distribution<float> dist{0.0f, sqrtf(2.0f / (dim_in + dim_out))};
        for (float& w : W) w = dist(gen);
    }

    void forward(const float* x, int rows, vector<float>& output) {
        /*
            Con $X \in \mathbb{R}^{R \times d_{in}}$ ($R$ filas: 100): $$W \in \mathbb{R}^{d_{in} \times d_{out}},\ b \in \mathbb{R}^{d_{out}}$$

            
            Elemento por elemento: $$\boxed{Y_{ij} = b_j + \sum_{k=1}^{d_{in}} X_{ik}\, W_{kj}}$$
        */

        x_cache = x;
        rows_cache = rows;
        output.resize(rows * dim_out);

        for (int i = 0; i < rows; ++i) {
            float* out_j = &output[i * dim_out];
            for (int j = 0; j < dim_out; ++j) // $b_j$
                out_j[j] = b[j];
            
            for (int k = 0; k < dim_in; ++k) { // $\sum_{k=1}^{d_{in}} X_{ik}\, W_{kj}$
                float x_ik = x[i * dim_in + k];
                const float* w_kj = &W[k * dim_out];
                for (int j = 0; j < dim_out; ++j) 
                    out_j[j] += x_ik * w_kj[j];
            }
        }
    }

    vector<float> backward(const vector<float>& G) {
        /*
            
            Dado $G = \frac{\partial L}{\partial Y} \in \mathbb{R}^{R \times d_{out}}$: $$\boxed{\frac{\partial L}{\partial W} = X^{\top} G, \qquad \frac{\partial L}{\partial b_j} = \sum_{i=1}^{R} G_{ij}, \qquad \frac{\partial L}{\partial X} = G\, W^{\top}}$$
        
        */

        // G.resize(rows_cache * dim_out);
        vector<float> dX(rows_cache * dim_in);

        for (int i = 0; i < rows_cache; ++i) {
            const float* G_i = &G[i * dim_out];
            for (int j = 0; j < dim_out; ++j)  
                db[j] += G_i[j];

            for (int k = 0; k < dim_in; ++k) {
                float x_k = x_cache[i * dim_in + k];
                float acc = 0.0f;
                for (int j = 0; j < dim_out; j++) {
                    dW[k * dim_out + j] += x_k * G_i[j];   // dW = X^T G
                    acc += G_i[j] * W[k * dim_out + j];   // dX = G W^T
                }
                dX[i * dim_in + k] = acc;
            }
        }

        return dX;
    }

    void zero_grad() {
        fill(dW.begin(), dW.end(), 0.0f);
        fill(db.begin(), db.end(), 0.0f);
    }
};

struct FeedForwardNetwork {
    Linear fc1{dim_model, 4 * dim_model};   // W1, b1
    Linear fc2{4 * dim_model, dim_model};   // W2, b2
    GELU gelu;
    vector<float> Z, H;   // cachés

    FeedForwardNetwork() {}

    void forward(const float* x, vector<float>& output) {
        /*
            Dimensiones
            $X \in \mathbb{R}^{N \times d}$ (entrada, $N = 100$ patches).
            $W_1 \in \mathbb{R}^{d \times 4d}$, $b_1 \in \mathbb{R}^{4d}$.
            $W_2 \in \mathbb{R}^{4d \times d}$, $b_2 \in \mathbb{R}^{d}$.
            
            Forward

            $$\boxed{Z = X W_1 + \mathbf{1}\,b_1^{\top} \in \mathbb{R}^{N \times 4d}}$$
            
            $$\boxed{H = \text{GELU}(Z) \in \mathbb{R}^{N \times 4d}}$$
            
            $$\boxed{Y = H W_2 + \mathbf{1}\,b_2^{\top} \in \mathbb{R}^{N \times d}}$$

            Todo junto:
            
            $$\boxed{\text{FFN}(X) = \text{GELU}(X W_1 + b_1)\, W_2 + b_2}$$
        */

        fc1.forward(x, num_patches, Z);               // Z = X W1 + b1
        gelu.forward(Z, H);                           // H = GELU(Z)
        fc2.forward(H.data(), num_patches, output);   // Y = H W2 + b2
    }

    vector<float> backward(const vector<float>& G) {
        vector<float> dH = fc2.backward(G);  // dW2, db2, dH = G W2^T
        vector<float> dZ;
        gelu.backward(dH, dZ);    // dZ = dH * GELU'(Z)
        return fc1.backward(dZ);  // dW1, db1, dX = dZ W1^T
    }

    void zero_grad() {
        fc1.zero_grad();
        fc2.zero_grad();
    }
};

struct Normalization {
    vector<float> gamma, beta;      // [d] parámetros aprendibles (gain, bias)
    vector<float> dgamma, dbeta;    // gradientes
    vector<float> xhat;             // caché: [N * d] $xhat = \hat{x}_i$
    vector<float> inv_std;          // caché: [N]  (1 / sqrt(var + eps))
    static constexpr float epsilon = 1e-5f;

    Normalization() {
        gamma.assign(dim_model, 1.0f);
        beta.assign(dim_model, 0.0f);
        dgamma.assign(dim_model, 0.0f);
        dbeta.assign(dim_model, 0.0f);
    }

    void forward(const float* x, vector<float>& output) {
        /*
            
        1. Media por fila (patch $i$): $$\boxed{\mu_i = \frac{1}{d}\sum_{j=1}^{d} x_{ij}}$$

            
            
            2. Varianza por fila: $$\boxed{\sigma_i^2 = \frac{1}{d}\sum_{j=1}^{d} (x_{ij} - \mu_i)^2}$$

            
            
            3. Normalización: $$\boxed{\hat{x}_{ij} = \frac{x_{ij} - \mu_i}{\sqrt{\sigma_i^2 + \varepsilon}}, \qquad \varepsilon \approx 10^{-5}}$$

            
            4. Escala y desplazamiento: $$\boxed{y_{ij} = \gamma_j\, \hat{x}_{ij} + \beta_j}$$
        */
        
        output.resize(num_patches * dim_model);
        xhat.resize(num_patches * dim_model);
        inv_std.resize(num_patches);

        for (int i = 0; i < num_patches; ++i) {
            const float* x_i = x + i * dim_model; // resumido

            float mu = 0.0f;                              // media de la fila i
            for (int j = 0; j < dim_model; ++j) mu += x_i[j];
            mu /= dim_model;

            float var = 0.0f;                             // varianza de la fila i
            for (int j = 0; j < dim_model; ++j) { float c = x_i[j] - mu; var += c * c; }
            var /= dim_model;

            float s = 1.0f / sqrtf(var + epsilon);
            inv_std[i] = s;

            for (int j = 0; j < dim_model; ++j) {
                xhat[i * dim_model + j]   = (x_i[j] - mu) * s;
                output[i * dim_model + j] = gamma[j] * xhat[i * dim_model + j] + beta[j];
            }
        }
    }

    vector<float> backward(const vector<float>& G) {
        /*
         
            $$\boxed{\frac{\partial L}{\partial x_{ij}} = \frac{s_i}{d}\left(d\,d\hat{x}_{ij} - \sum_{k} d\hat{x}_{ik} - \hat{x}_{ij}\sum_{k} d\hat{x}_{ik}\,\hat{x}_{ik}\right), \qquad d\hat{x}_{ij} = G_{ij}\gamma_j}$$
        
        */

        vector<float> output(num_patches * dim_model);
        vector<float> dXhat(dim_model);                       // temporal: una sola fila

        for (int i = 0; i < num_patches; ++i) {
            float sum_dXhat = 0.0f, sum_dXhat_xhat = 0.0f;   // reiniciar por fila

            for (int j = 0; j < dim_model; ++j) {
                float g  = G[i * dim_model + j];
                float xh = xhat[i * dim_model + j];
                dXhat[j] = g * gamma[j];                      // dxhat_ij = G_ij * gamma_j
                sum_dXhat      += dXhat[j];
                sum_dXhat_xhat += dXhat[j] * xh;
                dgamma[j] += g * xh;                          // gradientes de los parámetros
                dbeta[j]  += g;
            }

            for (int j = 0; j < dim_model; ++j)
                output[i * dim_model + j] = inv_std[i] / dim_model * (dim_model * dXhat[j] - sum_dXhat - xhat[i * dim_model + j] * sum_dXhat_xhat);
        }
        return output;
    }

    void zero_grad() {
        fill(dgamma.begin(), dgamma.end(), 0.0f);
        fill(dbeta.begin(), dbeta.end(), 0.0f);
    }
};

struct TransformerBlock {
    // juntar las piezas
    MultiHeadAtenttion mha;
    Normalization n1, n2;
    FeedForwardNetwork ffn;

    vector<float> a, m, h1, b, f;
    const int S = num_patches * dim_model;

    TransformerBlock() {}

    void forward(const float* x, vector<float>& output) {
        n1.forward(x, a);
        mha.forward(a.data(), m);
        h1.resize(S);
        for (int i = 0; i < S; ++i)
            h1[i] = x[i] + m[i];      // residual conexion (1)

        n2.forward(h1.data(), b);
        ffn.forward(b.data(), f);
        output.resize(S);
        for (int i = 0; i < S; ++i)
            output[i] = h1[i] + f[i]; // residual conexion (2)
        // supuestamente es mejor aplicar el n1, n2 antes de pasar a las capas mha y ffn
    }

    vector<float> backward(const vector<float>& G) {
        vector<float> dh1 = n2.backward(ffn.backward(G));    // camino por ffn y n2
        for (int i = 0; i < S; ++i) dh1[i] += G[i];          // suma el atajo de la residual 2

        vector<float> dx = n1.backward(mha.backward(dh1));   // camino por mha y n1
        for (int i = 0; i < S; ++i) dx[i] += dh1[i];         // suma el atajo de la residual 1
        return dx;
    }

    void zero_grad() {
        mha.zero_grad();
        n1.zero_grad();
        n2.zero_grad(); 
        ffn.zero_grad();
    }
};

struct VisionTransformer {
    int num_classes = 10; // faltaba esto segun gemini

    Embedding emb;
    vector<TransformerBlock> blocks;
    Normalization ln_f; // Layer Normalization Final
    Linear head{dim_model, num_classes};
    Softmax softmax;

    vector<float> e; // cache [dim_model] 

    VisionTransformer(int num_layers) {
        blocks.resize(num_layers);
    }

    float forward(const float* x, int label, vector<float>& probs) { // devuelve el loss de la img y deja las probs
        /*
           
            $$\boxed{\hat{H} = \text{LN}_f(H) \in \mathbb{R}^{N \times d}, \qquad e = \frac{1}{N}\sum_{i=1}^{N} \hat{H}_i \in \mathbb{R}^{d}}$$
            
              
            $$\boxed{\text{logits} = e\,W_{cls} + b_{cls} \in \mathbb{R}^{10}, \qquad y = \text{softmax}(\text{logits}), \qquad L = -\log y_c}$$
        */

        vector<float> H;
        emb.forward(x, H); // [100, dim_model]

        vector<float> H_next;
        for (auto& block : blocks) {
            block.forward(H.data(), H_next);
            H = move(H_next);
        }

        vector<float> H_hat; // $\hat{H}$
        ln_f.forward(H.data(), H_hat);

        e.assign(dim_model, 0.0f);
        for (int i = 0; i < num_patches; ++i) {
            const float* row = &H_hat[i * dim_model];
            for (int j = 0; j < dim_model; ++j)
                e[j] += row[j] * inv_N;
        }

        vector<float> logits;
        head.forward(e.data(), 1, logits);

        // Softmax + CrossEntropy Loss
        softmax.forward(logits, probs);
        return softmax.crossEntropyLoss(logits, label);
    }   

    void backward(int label, float scale = 1.0f) {
        /*
            $$\boxed{d\,\text{logits} = y - \mathbb{1}[i = c]}$$
            
            $$\boxed{dW_{cls} = e^{\top}\, d\,\text{logits}, \qquad db_{cls} = d\,\text{logits}, \qquad de = d\,\text{logits}\; W_{cls}^{\top}}$$

            El promedio reparte el gradiente en partes iguales entre los patches, y después pasa por el backward de la Normaliation final:

            $$\boxed{d\hat{H}_i = \frac{1}{N}\, de \quad \text{para cada } i, \qquad dH = \text{LN}_f^{\,bwd}(d\hat{H})}$$
        */
    
        vector<float> d_logits;
        softmax.backward(d_logits, label, scale);
        
        vector<float> d_e = head.backward(d_logits);

        vector<float> d_H_hat(num_patches * dim_model); // $d\hat{H}$ lo mismo que en forward
        for (int i = 0; i < num_patches; ++i) {
            float* row = &d_H_hat[i * dim_model];
            for (int j = 0; j < dim_model; ++j)
                row[j] = d_e[j] * inv_N;
        }

        vector<float> d_H = ln_f.backward(d_H_hat); // $\hat{H}$ gemini
        for (int l = (int)blocks.size() - 1; l >= 0; --l)
            d_H = blocks[l].backward(d_H);

        emb.backward(d_H); // backward embedding
    }

    vector<pair<vector<float>*, vector<float>*>> params() { // (gemini) esto llama Adam, tipo tiene sintaxis compleja notendo 
        vector<pair<vector<float>*, vector<float>*>> p = {
            {&emb.W_proj, &emb.dW_proj}, {&emb.b_proj, &emb.db_proj},
            {&emb.pos_emb, &emb.dpos_emb},
            {&ln_f.gamma, &ln_f.dgamma}, {&ln_f.beta, &ln_f.dbeta},
            {&head.W, &head.dW}, {&head.b, &head.db}};
        for (auto& blk : blocks) {
            p.push_back({&blk.mha.Wq, &blk.mha.dWq}); p.push_back({&blk.mha.Wk, &blk.mha.dWk});
            p.push_back({&blk.mha.Wv, &blk.mha.dWv}); p.push_back({&blk.mha.Wo, &blk.mha.dWo});
            p.push_back({&blk.n1.gamma, &blk.n1.dgamma}); p.push_back({&blk.n1.beta, &blk.n1.dbeta});
            p.push_back({&blk.n2.gamma, &blk.n2.dgamma}); p.push_back({&blk.n2.beta, &blk.n2.dbeta});
            p.push_back({&blk.ffn.fc1.W, &blk.ffn.fc1.dW}); p.push_back({&blk.ffn.fc1.b, &blk.ffn.fc1.db});
            p.push_back({&blk.ffn.fc2.W, &blk.ffn.fc2.dW}); p.push_back({&blk.ffn.fc2.b, &blk.ffn.fc2.db});
        }
        return p;
    }
    // Inferencia pura: no necesita label real, devuelve las 10 probabilidades
    void predict(const float* x, vector<float>& probs) {
        vector<float> H;
        emb.forward(x, H);

        vector<float> H_next;
        for (auto& block : blocks) {
            block.forward(H.data(), H_next);
            H = move(H_next);
        }

        vector<float> H_hat;
        ln_f.forward(H.data(), H_hat);

        e.assign(dim_model, 0.0f);
        for (int i = 0; i < num_patches; ++i) {
            const float* row = &H_hat[i * dim_model];
            for (int j = 0; j < dim_model; ++j)
                e[j] += row[j] * inv_N;
        }

        vector<float> logits;
        head.forward(e.data(), 1, logits);
        softmax.forward(logits, probs);
    }
    // Guarda todos los pesos entrenados en un archivo binario
    void saveWeights(const string& path) {
        ofstream out(path, ios::binary);
        if (!out) { cerr << "[ERROR] No se pudo guardar " << path << "\n"; return; }
        for (auto& p : params()) {
            out.write(reinterpret_cast<const char*>(p.first->data()), p.first->size() * sizeof(float));
        }
        cout << "[OK] Pesos guardados en " << path << "\n";
    }
    // Carga los pesos desde el archivo binario
    bool loadWeights(const string& path) {
        ifstream in(path, ios::binary);
        if (!in) return false;
        for (auto& p : params()) {
            in.read(reinterpret_cast<char*>(p.first->data()), p.first->size() * sizeof(float));
        }
        return in.good();
    }
  
    void zero_grad() {
        emb.zero_grad();
        for (auto& block : blocks)
            block.zero_grad();
        ln_f.zero_grad();
        head.zero_grad();
    }
};

struct Adam {
    /*

        1. gradiente: $$\boxed{g_t = \frac{\partial L}{\partial \theta}\bigg|_{\theta_{t-1}}}$$
    
        
        2. momentum1 (direccion): $$\boxed{m_t = \beta_1\, m_{t-1} + (1 - \beta_1)\, g_t}$$
    
        
        3. momentum2 (escala) $$\boxed{v_t = \beta_2\, v_{t-1} + (1 - \beta_2)\, g_t^{2}}$$
    
        
        4. correccion de sesgo $$\boxed{\hat{m}_t = \frac{m_t}{1 - \beta_1^{\,t}}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^{\,t}}}$$
   
        
        5. updates $$\boxed{\theta_t = \theta_{t-1} - \alpha\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}}$$


        cada paso $t = 1, 2, 3, \ldots$ 
    */

    struct State {
        vector<float> mM, mV; // momentum media, momentum varianza
    };

    float lr = 1e-3f, beta1 = 0.9f, beta2 = 0.999f, epsilon = 1e-8f; // lr = Learning Rate $\alpha$
    double bc1 = 1.0, bc2 = 1.0;
    int t = 0;
    
    Adam() {}

    void beginStep() {
        t++;
        bc1 = 1.0 - pow((double)beta1, t);
        bc2 = 1.0 - pow((double)beta2, t);
    }

    void update(vector<float>& w, const vector<float>& dw, State& S) {
        if (S.mM.empty()) { 
            S.mM.assign(w.size(), 0.0f);
            S.mV.assign(w.size(), 0.0f);
        }

        for (size_t i = 0; i < w.size(); ++i) {
            float g = dw[i];
            S.mM[i] = beta1 * S.mM[i] + (1.0f - beta1) * g;     // $m_t$ 
            S.mV[i] = beta2 * S.mV[i] + (1.0f - beta2) * g * g; // $v_t$ 

            float m_hat = (float)(S.mM[i] / bc1); // $\hat{m_t}$ 
            float v_hat = (float)(S.mV[i] / bc2); // $\hat{v_t}$ 
            
            w[i] -= lr * m_hat / (sqrtf(v_hat) + epsilon);
        }
    }
};


#include "model.h"
#include <fstream>
#include <numeric>
#include <chrono>
#include <iomanip>

int argmax(const vector<float>& v) {
    return (int)distance(v.begin(), max_element(v.begin(), v.end()));
}

int main() {
    auto t_start = chrono::steady_clock::now();

    cout << "[1/4] Inicializando VisionTransformer...\n";
    VisionTransformer model(2);
    Adam adam;
    auto P = model.params();
    vector<Adam::State> st(P.size());

    size_t total_params = 0;
    for (const auto& pair : P) total_params += pair.first->size();

    cout << "      -> Bloques: 2 | dim_model: " << dim_model
         << " | num_heads: " << num_heads
         << " | Parametros entrenables: " << total_params << "\n";

    cout << "[2/4] Cargando dataset/mnist-converted.bin...\n";
    constexpr int N_IMG = 70000; // 70000 imagens
    constexpr int IMG_FLOATS = num_patches * patch_dim;
    vector<float> images(N_IMG * IMG_FLOATS);
    vector<int> labels(N_IMG);

    ifstream f("dataset/mnist-converted.bin", ios::binary);
    if (!f) {
        cerr << "[X] No se pudo abrir dataset/mnist-converted.bin\n";
        return 1;
    }

    int loaded = 0;
    for (int n = 0; n < N_IMG; ++n) {
        unsigned char lab;
        if (!f.read((char*)&lab, 1)) break;
        if (!f.read((char*)&images[n * IMG_FLOATS], IMG_FLOATS * sizeof(float))) break;
        labels[n] = lab;
        loaded++;
    }
    cout << "      -> Imagenes cargadas: " << loaded << "/" << N_IMG
         << " (" << fixed << setprecision(2)
         << (loaded * IMG_FLOATS * sizeof(float)) / (1024.0 * 1024.0) << " MB en RAM)\n";

    if (loaded < N_IMG) {
        cerr << "[X] Dataset incompleto.\n";
        return 1;
    }

    // 60000 para train y 10000 para validacion
    constexpr int VAL_SIZE = 10000;
    constexpr int TRAIN_SIZE = N_IMG - VAL_SIZE;

    // Train
    constexpr int EPOCHS = 5, B = 32;
    vector<int> idx(TRAIN_SIZE);
    iota(idx.begin(), idx.end(), 0);
    vector<float> probs;

    cout << "[3/4] Iniciando entrenamiento (" << EPOCHS << " epocas | batch_size=" << B
         << " | lr=" << adam.lr << ")...\n\n";

    int total_steps = TRAIN_SIZE / B;

    for (int e = 0; e < EPOCHS; ++e) {
        auto t_ep0 = chrono::steady_clock::now();
        shuffle(idx.begin(), idx.end(), gen);

        float train_loss = 0.0f;
        int train_correct = 0;
        int processed = 0;

        for (int s = 0; s + B <= TRAIN_SIZE; s += B) {
            model.zero_grad();
            float batch_loss = 0.0f;

            for (int b = 0; b < B; ++b) {
                int i = idx[s + b];
                float l = model.forward(&images[i * IMG_FLOATS], labels[i], probs);
                batch_loss += l;
                if (argmax(probs) == labels[i]) train_correct++;
                model.backward(labels[i], 1.0f / B);
            }

            adam.beginStep();
            for (size_t p = 0; p < P.size(); ++p)
                adam.update(*P[p].first, *P[p].second, st[p]);

            train_loss += batch_loss;
            processed += B;

            // ver progreso cada 20 batches
            int current_step = (s / B) + 1;
            if (current_step % 20 == 0 || current_step == total_steps)
                cout << "\r  Epoch " << (e + 1) << "/" << EPOCHS << " | Batch " << setw(3) << current_step << "/" << total_steps << " | Loss actual: " << fixed << setprecision(4) << (batch_loss / B) << " | Acc acum: " << setprecision(1) << (100.0 * train_correct / processed) << "%" << flush;
        }

        float val_loss = 0.0f;
        int val_correct = 0;
        for (int i = TRAIN_SIZE; i < N_IMG; ++i) {
            val_loss += model.forward(&images[i * IMG_FLOATS], labels[i], probs);
            if (argmax(probs) == labels[i]) val_correct++;
        }

        auto t_ep1 = chrono::steady_clock::now();
        double ep_secs = chrono::duration<double>(t_ep1 - t_ep0).count();

        cout << "\r  Epoch " << (e + 1) << "/" << EPOCHS
             << " | Train Loss: " << fixed << setprecision(4) << (train_loss / processed)
             << " | Train Acc: " << setprecision(2) << (100.0 * train_correct / processed) << "%"
             << " | Val Loss: " << setprecision(4) << (val_loss / VAL_SIZE)
             << " | Val Acc: " << setprecision(2) << (100.0 * val_correct / VAL_SIZE) << "%"
             << " | Tiempo: " << setprecision(2) << ep_secs << "s\n";
    }

    cout << "\n[4/4] Ejemplos de prediccion en validacion:\n";
    for (int i = TRAIN_SIZE; i < TRAIN_SIZE + 8; ++i) {
        model.forward(&images[i * IMG_FLOATS], labels[i], probs);
        int pred = argmax(probs);
        cout << "      Img #" << i << " -> Real: " << labels[i]
             << " | Predicho: " << pred
             << " (confianza: " << fixed << setprecision(1) << (probs[pred] * 100.0f) << "%)"
             << (pred == labels[i] ? " [OK]\n" : " [FAIL]\n");
    }

    model.saveWeights("dataset/weights.bin");
    auto t_end = chrono::steady_clock::now();
    double total_secs = chrono::duration<double>(t_end - t_start).count();
    cout << "\nEntrenamiento finalizado en " << fixed << setprecision(2) << total_secs << "s.\n";

    return 0;
}

// g++ -O3 -march=native src/setup.cpp -o setup && ./setup
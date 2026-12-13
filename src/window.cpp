#include <SDL2/SDL.h>
#include "model.h" // modelo llm
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iomanip>
using namespace std;

vector<float> embeddingPrepare(const Uint8 grid[28][28]) {
    float padded[30][30] = {};   // ceros, incluye el borde de 1 px

    for (int y = 0; y < 28; y++)
        for (int x = 0; x < 28; x++)
            padded[y + 1][x + 1] = grid[y][x] / 255.0f;   // invertir si hace falta: (255 - grid[y][x])

    vector<float> patches(100 * 9);
    int idx = 0;
    for (int py = 0; py < 10; py++)
        for (int px = 0; px < 10; px++)
            for (int dy = 0; dy < 3; dy++)
                for (int dx = 0; dx < 3; dx++) // O(n^4)
                    patches[idx++] = padded[py * 3 + dy][px * 3 + dx];

    return patches;   // pasarlo a embedding.forward con patches.data()
}

// gemini
void paint(Uint8 grid[28][28], int cx, int cy, float dureza) {
    if (dureza > 1.0f) dureza = 1.0f;
    if (dureza < 0.0f) dureza = 0.0f;

    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int nx = cx + dx;
            int ny = cy + dy;

            // Verifica que no se salga de la cuadrícula 28x28
            if (nx >= 0 && nx < 28 && ny >= 0 && ny < 28) {
                float dist = sqrtf(dx * dx + dy * dy);

                int add = 0;
                if (dist == 0.0f) add = 255 * dureza;
                else if (dist <= 1.0f) add = 110 * dureza;
                else add = 60 * dureza;

                grid[ny][nx] = min(255, grid[ny][nx] + add);
            }
        }
    }
}

bool isEmpty(const Uint8 grid[28][28]) {
    for (int i = 0; i < 28; i++)
        for (int j = 0; j < 28; j++)
            if (grid[i][j] != 0.0f) return false;
    return true;
}

int main()
{
    VisionTransformer model(2); // Misma cantidad de bloques (2) que en setup.cpp
    if (!model.loadWeights("dataset/weights.bin")) {
        cerr << "[X] No se pudo cargar dataset/weights.bin. Ejecuta ./setup primero.\n";
        return 1;
    }
    cout << "[+] Modelo cargado.\n";


    // init configuration
    SDL_Init(SDL_INIT_VIDEO);

    Uint8 grid[28][28] = {0};
    bool running = true;
    SDL_Event event;
    float dureza = 0.15f; // %
    int frame_count = 0;

    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;
    SDL_CreateWindowAndRenderer(280, 280, SDL_WINDOW_RESIZABLE, &window, &renderer);
    SDL_SetWindowTitle(window, "NumberIA Drawer");
    SDL_RenderSetLogicalSize(renderer, 28, 28);

    while(running) {
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_QUIT || event.key.keysym.scancode == SDL_SCANCODE_ESCAPE) {
                running = false; 
            }

            if (event.type == SDL_MOUSEBUTTONDOWN && event.button.button == SDL_BUTTON_LEFT) {
                paint(grid, event.button.x, event.button.y, dureza);
            }

            if (event.type == SDL_MOUSEMOTION && (event.motion.state & SDL_BUTTON_LMASK)) {
                paint(grid, event.button.x, event.button.y, dureza);
            }

            if (event.type == SDL_MOUSEMOTION && (event.motion.state & SDL_BUTTON_RMASK)) {
                int x = event.motion.x;
                int y = event.motion.y;
                if (x >= 0 && x < 28 && y >= 0 && y < 28) grid[y][x] = 0;
            }
            
            if (event.type == SDL_KEYDOWN && event.key.keysym.scancode == SDL_SCANCODE_C) {
                for (int y = 0; y < 28; y++)
                    for (int x = 0; x < 28; x++)
                        grid[y][x] = 0;
            }
        }
        
        if (frame_count >= 10) {
            if (!isEmpty(grid)) {
                vector<float> input_embedding = embeddingPrepare(grid);
                vector<float> probs;
                model.predict(input_embedding.data(), probs);

                int pred = (int)distance(probs.begin(), max_element(probs.begin(), probs.end()));

                // cout << "\033[2J\033[H"; // limpia la consola
                cout << "\033[2J\033[H"
                << "==============================\n"
                << "  Numero predicho: " << pred << " (" << fixed << setprecision(1) << (probs[pred] * 100.0f) << "% de confianza)\n"
                << "==============================\n"
                << flush;

                for (int d = 0; d < 10; ++d)
                    cout << "  [" << d << "]: " << setw(5) << setprecision(1) << (probs[d] * 100.0f) << "%\n";
            }
            frame_count = 0;
        }

        SDL_SetRenderDrawColor(renderer, 0, 0, 0, 255);
        SDL_RenderClear(renderer);

        SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255);
        for (int y = 0; y < 28; y++) {
            for (int x = 0; x < 28; x++) {
                Uint8 val = grid[y][x];
                if (val > 0) {
                    SDL_SetRenderDrawColor(renderer, val, val, val, 255);
                    SDL_RenderDrawPoint(renderer, x, y);
                }
            }
        }

        SDL_RenderPresent(renderer);
        ++frame_count;
        SDL_Delay(16);
    }

    
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}

// ESQ   = quit
//   C   = clear
// mouse = draw
// g++ src/window.cpp -o window $(sdl2-config --cflags --libs) && ./window
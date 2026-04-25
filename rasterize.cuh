#pragma once
#include <cuda_runtime.h>
#include "projection.cuh"
#include "tile.cuh"

#define GS_BLOCK_SIZE 256  

struct Image {
    float* r;       
    float* g;       
    float* b;       
    int width;
    int height;
};

Image alloc_image(int width, int height);
void  free_image(Image& img);

void save_ppm(const Image& img, const char* filepath);

void rasterize(
    const Gaussian2D*     d_proj,
    const TileAssignment& tiles,
    const Image&          output,
    const Camera&         cam
);


#pragma once
#include <cuda_runtime.h>
#include "projection.cuh"
#include "sort.cuh"
#include<stdint.h>

#define GS_TILE_SIZE 16    

inline int num_tiles_x(int width)  { return (width  + GS_TILE_SIZE-1) / GS_TILE_SIZE; }
inline int num_tiles_y(int height) { return (height + GS_TILE_SIZE-1) / GS_TILE_SIZE; }
inline int num_tiles(int width, int height) {
    return num_tiles_x(width) * num_tiles_y(height);
}

struct TileAssignment {
    uint64_t* keys;    
    int*      gauss_idx;

    int* tile_start;
    int* tile_end;

    int  num_entries;   
    int  num_tiles;     
};

TileAssignment alloc_tile_assignment(int max_entries, int n_tiles);

void free_tile_assignment(TileAssignment& t);

void assign_tiles(
    const Gaussian2D* d_proj,
    const SortedGaussians& sorted,
    const Camera& cam,
    TileAssignment& tiles,
    void** d_temp_storage,
    size_t& temp_storage_bytes
);
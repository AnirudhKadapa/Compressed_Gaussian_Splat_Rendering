#pragma once
#include <cuda_runtime.h>
#include "projection.cuh"

struct SortedGaussians {
    float* depths;      
    int*   indices;     
    int    count;       
};


SortedGaussians alloc_sorted(int max_N);

void free_sorted(SortedGaussians& s);
void sort_by_depth(
    const Gaussian2D* d_proj,
    int N,
    SortedGaussians& sorted,
    void** d_temp_storage,
    size_t& temp_storage_bytes
);
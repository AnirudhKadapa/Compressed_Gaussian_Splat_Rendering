#include "sort.cuh"
#include "projection.cuh"
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>


__global__ void compact_valid(
    const Gaussian2D* proj,     
    int N,                      
    float* out_depths,          
    int*   out_indices,         
    int*   counter              
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    if (!proj[idx].valid) return;

    int out_idx = atomicAdd(counter, 1);
    out_depths[out_idx]  = proj[idx].depth;
    out_indices[out_idx] = idx;
}

SortedGaussians alloc_sorted(int max_N) {
    SortedGaussians s;
    s.count = 0;
    cudaMalloc(&s.depths,  max_N * sizeof(float));
    cudaMalloc(&s.indices, max_N * sizeof(int));
    return s;
}

void free_sorted(SortedGaussians& s) {
    cudaFree(s.depths);
    cudaFree(s.indices);
    s.count = 0;
}

void sort_by_depth(
    const Gaussian2D* d_proj,   
    int N,                       
    SortedGaussians& sorted,     
    void** d_temp_storage,       
    size_t& temp_storage_bytes   
) {

    float* d_depths_unsorted;
    int*   d_indices_unsorted;
    int*   d_counter;
    cudaMalloc(&d_depths_unsorted,  N * sizeof(float));
    cudaMalloc(&d_indices_unsorted, N * sizeof(int));
    cudaMalloc(&d_counter,          sizeof(int));
    cudaMemset(d_counter, 0, sizeof(int));

    dim3 block(256);
    dim3 grid((N + 255) / 256);
    compact_valid<<<grid, block>>>(
        d_proj, N,
        d_depths_unsorted,
        d_indices_unsorted,
        d_counter
    );

    int valid_count;
    cudaMemcpy(&valid_count, d_counter, sizeof(int), cudaMemcpyDeviceToHost);
    sorted.count = valid_count;

    if (valid_count == 0) {
        cudaFree(d_depths_unsorted);
        cudaFree(d_indices_unsorted);
        cudaFree(d_counter);
        return;
    }

    size_t needed = 0;
    cub::DeviceRadixSort::SortPairsDescending(
        nullptr, needed,
        d_depths_unsorted, sorted.depths,
        d_indices_unsorted, sorted.indices,
        valid_count
    );

    if (needed > temp_storage_bytes) {
        if (*d_temp_storage) cudaFree(*d_temp_storage);
        cudaMalloc(d_temp_storage, needed);
        temp_storage_bytes = needed;
    }

    cub::DeviceRadixSort::SortPairsDescending(
        *d_temp_storage, temp_storage_bytes,
        d_depths_unsorted, sorted.depths,
        d_indices_unsorted, sorted.indices,
        valid_count
    );

    cudaFree(d_depths_unsorted);
    cudaFree(d_indices_unsorted);
    cudaFree(d_counter);
}
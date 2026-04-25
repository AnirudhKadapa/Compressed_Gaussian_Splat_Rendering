#include "tile.cuh"
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <stdio.h>
#include <float.h>


TileAssignment alloc_tile_assignment(int max_entries, int n_tiles) {
    TileAssignment t;
    t.num_entries = 0;
    t.num_tiles   = n_tiles;
    cudaMalloc(&t.keys,       max_entries * sizeof(uint64_t));
    cudaMalloc(&t.gauss_idx,  max_entries * sizeof(int));
    cudaMalloc(&t.tile_start, n_tiles     * sizeof(int));
    cudaMalloc(&t.tile_end,   n_tiles     * sizeof(int));
    return t;
}

void free_tile_assignment(TileAssignment& t) {
    cudaFree(t.keys);
    cudaFree(t.gauss_idx);
    cudaFree(t.tile_start);
    cudaFree(t.tile_end);
    t.num_entries = 0;
}

__global__ void count_tile_overlaps(
    const Gaussian2D* proj,     
    const SortedGaussians sorted,
    int tiles_x,                
    int tiles_y,                
    int* overlap_counts         
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sorted.count) return;

    int idx = sorted.indices[i];
    const Gaussian2D& g = proj[idx];

    // tile range this Gaussian's bbox covers
    int tx_min = g.bbox_xmin / GS_TILE_SIZE;
    int tx_max = (g.bbox_xmax - 1) / GS_TILE_SIZE;
    int ty_min = g.bbox_ymin / GS_TILE_SIZE;
    int ty_max = (g.bbox_ymax - 1) / GS_TILE_SIZE;

    // clamp to valid tile range
    tx_min = max(0, tx_min);
    tx_max = min(tiles_x - 1, tx_max);
    ty_min = max(0, ty_min);
    ty_max = min(tiles_y - 1, ty_max);

    overlap_counts[i] = (tx_max - tx_min + 1) * (ty_max - ty_min + 1);
}

__global__ void emit_tile_keys(
    const Gaussian2D* proj,
    const SortedGaussians sorted,
    int tiles_x,
    int tiles_y,
    const int* offsets,
    uint64_t* keys,             
    int*      gauss_idx_out     
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sorted.count) return;

    int idx = sorted.indices[i];
    const Gaussian2D& g = proj[idx];

    // tile range
    int tx_min = max(0, g.bbox_xmin / GS_TILE_SIZE);
    int tx_max = min(tiles_x - 1, (g.bbox_xmax - 1) / GS_TILE_SIZE);
    int ty_min = max(0, g.bbox_ymin / GS_TILE_SIZE);
    int ty_max = min(tiles_y - 1, (g.bbox_ymax - 1) / GS_TILE_SIZE);
    

    uint32_t depth_bits = __float_as_uint(g.depth);

    int out_pos = offsets[i];

    for (int ty = ty_min; ty <= ty_max; ty++) {
        for (int tx = tx_min; tx <= tx_max; tx++) {
            int tile_id = ty * tiles_x + tx;

            uint64_t key = ((uint64_t)tile_id << 32) | (uint64_t)depth_bits;

            keys[out_pos]         = key;
            gauss_idx_out[out_pos] = idx;
            out_pos++;
        }
    }
}

__global__ void compute_tile_ranges(
    const uint64_t* sorted_keys,
    int num_entries,
    int* tile_start,
    int* tile_end,
    int num_tiles
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_entries) return;

    uint32_t tile_id = (uint32_t)(sorted_keys[i] >> 32);

    if (i == 0 || (uint32_t)(sorted_keys[i-1] >> 32) != tile_id) {
        tile_start[tile_id] = i;
    }

    if (i == num_entries-1 || (uint32_t)(sorted_keys[i+1] >> 32) != tile_id) {
        tile_end[tile_id] = i + 1;
    }
}

void assign_tiles(
    const Gaussian2D* d_proj,
    const SortedGaussians& sorted,
    const Camera& cam,
    TileAssignment& tiles,
    void** d_temp_storage,
    size_t& temp_storage_bytes
) {
    if (sorted.count == 0) {
        tiles.num_entries = 0;
        return;
    }

    int tx = num_tiles_x(cam.width);
    int ty = num_tiles_y(cam.height);
    int n_tiles = tx * ty;

    dim3 block(256);
    dim3 grid((sorted.count + 255) / 256);

    int* d_overlap_counts;
    cudaMalloc(&d_overlap_counts, sorted.count * sizeof(int));

    count_tile_overlaps<<<grid, block>>>(
        d_proj, sorted, tx, ty, d_overlap_counts
    );

    int* d_offsets;
    cudaMalloc(&d_offsets, (sorted.count + 1) * sizeof(int));

    size_t needed = 0;
    cub::DeviceScan::ExclusiveSum(
        nullptr, needed,
        d_overlap_counts, d_offsets,
        sorted.count
    );

    if (needed > temp_storage_bytes) {
        if (*d_temp_storage) cudaFree(*d_temp_storage);
        cudaMalloc(d_temp_storage, needed);
        temp_storage_bytes = needed;
    }

    cub::DeviceScan::ExclusiveSum(
        *d_temp_storage, temp_storage_bytes,
        d_overlap_counts, d_offsets,
        sorted.count
    );

    int last_count, last_offset;
    cudaMemcpy(&last_count,  &d_overlap_counts[sorted.count - 1],
               sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&last_offset, &d_offsets[sorted.count - 1],
               sizeof(int), cudaMemcpyDeviceToHost);
    int total_entries = last_offset + last_count;
    tiles.num_entries = total_entries;

    emit_tile_keys<<<grid, block>>>(
        d_proj, sorted, tx, ty,
        d_offsets,
        tiles.keys,
        tiles.gauss_idx
    );

    uint64_t* d_keys_sorted;
    int*      d_idx_sorted;
    cudaMalloc(&d_keys_sorted, total_entries * sizeof(uint64_t));
    cudaMalloc(&d_idx_sorted,  total_entries * sizeof(int));

    needed = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, needed,
        tiles.keys,    d_keys_sorted,
        tiles.gauss_idx, d_idx_sorted,
        total_entries
    );

    if (needed > temp_storage_bytes) {
        if (*d_temp_storage) cudaFree(*d_temp_storage);
        cudaMalloc(d_temp_storage, needed);
        temp_storage_bytes = needed;
    }

    cub::DeviceRadixSort::SortPairs(
        *d_temp_storage, temp_storage_bytes,
        tiles.keys,    d_keys_sorted,
        tiles.gauss_idx, d_idx_sorted,
        total_entries
    );

    cudaMemcpy(tiles.keys,      d_keys_sorted,
               total_entries * sizeof(uint64_t), cudaMemcpyDeviceToDevice);
    cudaMemcpy(tiles.gauss_idx, d_idx_sorted,
               total_entries * sizeof(int),      cudaMemcpyDeviceToDevice);

    cudaMemset(tiles.tile_start, -1, n_tiles * sizeof(int));
    cudaMemset(tiles.tile_end,    0, n_tiles * sizeof(int));

    dim3 grid2((total_entries + 255) / 256);
    compute_tile_ranges<<<grid2, block>>>(
        tiles.keys, total_entries,
        tiles.tile_start, tiles.tile_end,
        n_tiles
    );

    cudaFree(d_overlap_counts);
    cudaFree(d_offsets);
    cudaFree(d_keys_sorted);
    cudaFree(d_idx_sorted);
}
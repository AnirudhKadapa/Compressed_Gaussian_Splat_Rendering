#include "rasterize.cuh"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "tile.cuh"

#define SMEM_BATCH 64

Image alloc_image(int width, int height) {
    Image img;
    img.width  = width;
    img.height = height;
    cudaMalloc(&img.r, width * height * sizeof(float));
    cudaMalloc(&img.g, width * height * sizeof(float));
    cudaMalloc(&img.b, width * height * sizeof(float));
    return img;
}

void free_image(Image& img) {
    cudaFree(img.r);
    cudaFree(img.g);
    cudaFree(img.b);
}

void save_ppm(const Image& img, const char* filepath) {
    int N = img.width * img.height;
    float* h_r = (float*)malloc(N * sizeof(float));
    float* h_g = (float*)malloc(N * sizeof(float));
    float* h_b = (float*)malloc(N * sizeof(float));
    cudaMemcpy(h_r, img.r, N*sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_g, img.g, N*sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_b, img.b, N*sizeof(float), cudaMemcpyDeviceToHost);
    FILE* f = fopen(filepath, "wb");
    fprintf(f, "P6\n%d %d\n255\n", img.width, img.height);
    for (int i = 0; i < N; i++) {
        uint8_t pr = (uint8_t)(fminf(1.0f, fmaxf(0.0f, h_r[i])) * 255.0f);
        uint8_t pg = (uint8_t)(fminf(1.0f, fmaxf(0.0f, h_g[i])) * 255.0f);
        uint8_t pb = (uint8_t)(fminf(1.0f, fmaxf(0.0f, h_b[i])) * 255.0f);
        fwrite(&pr, 1, 1, f);
        fwrite(&pg, 1, 1, f);
        fwrite(&pb, 1, 1, f);
    }
    fclose(f);
    free(h_r); free(h_g); free(h_b);
    printf("saved %s\n", filepath);
}

struct GaussianCache {
    float x, y;
    float inv00, inv01, inv11;  
    float r, g, b;
    float opacity;
};

__global__ void rasterize_kernel(
    const Gaussian2D* __restrict__ d_proj,
    const int*        __restrict__ gauss_idx,
    const int*        __restrict__ tile_start,
    const int*        __restrict__ tile_end,
    float* __restrict__ out_r,
    float* __restrict__ out_g,
    float* __restrict__ out_b,
    int width, int height,
    int tiles_x
) {
    int tile_x  = blockIdx.x;
    int tile_y  = blockIdx.y;
    int tile_id = tile_y * tiles_x + tile_x;

    int px = tile_x * GS_TILE_SIZE + threadIdx.x % GS_TILE_SIZE;
    int py = tile_y * GS_TILE_SIZE + threadIdx.x / GS_TILE_SIZE;

    bool inside = (px < width && py < height);

    float fx = (float)px + 0.5f;
    float fy = (float)py + 0.5f;

    __shared__ GaussianCache smem[SMEM_BATCH];

    __shared__ unsigned int warp_votes[8];
    __shared__ int any_active;

    float acc_r     = 0.0f;
    float acc_g     = 0.0f;
    float acc_b     = 0.0f;
    float acc_alpha = 0.0f;

    int start = __ldg(&tile_start[tile_id]);
    int end   = __ldg(&tile_end[tile_id]);

    if (start < 0 || start >= end) {
        if (inside) {
            int pixel_idx = py * width + px;
            out_r[pixel_idx] = 0.0f;
            out_g[pixel_idx] = 0.0f;
            out_b[pixel_idx] = 0.0f;
        }
        return;
    }

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    for (int base = start; base < end; base += SMEM_BATCH) {
        int batch_end  = min(base + SMEM_BATCH, end);
        int batch_size = batch_end - base;

        if (threadIdx.x < batch_size) {
            int g_idx = __ldg(&gauss_idx[base + threadIdx.x]);
            const Gaussian2D& gp = d_proj[g_idx];

            float det = gp.cov2d_0 * gp.cov2d_2 
                      - gp.cov2d_1 * gp.cov2d_1;

            if (gp.opacity < 1.0f/255.0f || det < 1e-6f) {
                smem[threadIdx.x].opacity = 0.0f;
            } else {
                float inv_det = 1.0f / det;
                smem[threadIdx.x].inv00   =  gp.cov2d_2 * inv_det;
                smem[threadIdx.x].inv01   = -gp.cov2d_1 * inv_det;
                smem[threadIdx.x].inv11   =  gp.cov2d_0 * inv_det;
                smem[threadIdx.x].x       = gp.x;
                smem[threadIdx.x].y       = gp.y;
                smem[threadIdx.x].r       = gp.r;
                smem[threadIdx.x].g       = gp.g;
                smem[threadIdx.x].b       = gp.b;
                smem[threadIdx.x].opacity = gp.opacity;
            }
        }
        __syncthreads();

        if (inside && acc_alpha < 0.9999f) {
            for (int j = 0; j < batch_size; j++) {
                GaussianCache& gc = smem[j];
                if (gc.opacity < 1.0f / 255.0f) continue;

                float dx   = fx - gc.x;
                float dy   = fy - gc.y;

                float maha = dx*dx*gc.inv00 
                           + 2.0f*dx*dy*gc.inv01 
                           + dy*dy*gc.inv11;

                float weight = __expf(-0.5f * maha);
                float alpha  = gc.opacity * weight;
                if (alpha < 1.0f / 255.0f) continue;

                float contrib  = alpha * (1.0f - acc_alpha);
                acc_r         += contrib * gc.r;
                acc_g         += contrib * gc.g;
                acc_b         += contrib * gc.b;
                acc_alpha     += contrib;

                if (acc_alpha >= 0.9999f) break;
            }
        }

        bool pixel_active = inside && (acc_alpha < 0.9999f);
        unsigned int ballot = __ballot_sync(0xFFFFFFFF, pixel_active);

        if (lane_id == 0)
            warp_votes[warp_id] = ballot;
        __syncthreads();

        if (threadIdx.x == 0) {
            any_active = 0;
            for (int w = 0; w < 8; w++)
                any_active |= warp_votes[w];
        }
        __syncthreads();

        if (!any_active) break;
    }

    if (inside) {
        int pixel_idx    = py * width + px;
        out_r[pixel_idx] = acc_r;
        out_g[pixel_idx] = acc_g;
        out_b[pixel_idx] = acc_b;
    }
}

void rasterize(
    const Gaussian2D*     d_proj,
    const TileAssignment& tiles,
    const Image&          output,
    const Camera&         cam
) {
    int tx = num_tiles_x(cam.width);
    int ty = num_tiles_y(cam.height);

    dim3 grid(tx, ty);
    dim3 block(GS_BLOCK_SIZE);

    rasterize_kernel<<<grid, block>>>(
        d_proj,
        tiles.gauss_idx,
        tiles.tile_start,
        tiles.tile_end,
        output.r, output.g, output.b,
        cam.width, cam.height,
        tx
    );

    cudaDeviceSynchronize();
}
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ply_loader.cuh"
#include "gaussian_f32.cuh"
#include "gaussian_polar.cuh"
#include "projection.cuh"
#include "projection_f32.cuh"
#include "projection_polar.cuh"
#include "sort.cuh"
#include "tile.cuh"
#include "rasterize.cuh"

//  Camera helper 
Camera make_camera(int width, int height) {
    Camera cam;
    cam.width  = width;
    cam.height = height;
    cam.near_plane = 0.2f;

    float fov_x = 60.0f * 3.14159265f / 180.0f;
    cam.fx = (width  * 0.5f) / tanf(fov_x * 0.5f);
    cam.fy = cam.fx;  
    cam.cx = width  * 0.5f;
    cam.cy = height * 0.5f;

    float view[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };
    memcpy(cam.view, view, sizeof(view));

    return cam;
}

// MSE evaluation 
float compute_mse(const Image& a, const Image& b) {
    int N = a.width * a.height;

    float* h_ar = (float*)malloc(N * sizeof(float));
    float* h_ag = (float*)malloc(N * sizeof(float));
    float* h_ab = (float*)malloc(N * sizeof(float));
    float* h_br = (float*)malloc(N * sizeof(float));
    float* h_bg = (float*)malloc(N * sizeof(float));
    float* h_bb = (float*)malloc(N * sizeof(float));

    cudaMemcpy(h_ar, a.r, N*sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ag, a.g, N*sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ab, a.b, N*sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_br, b.r, N*sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bg, b.g, N*sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bb, b.b, N*sizeof(float), cudaMemcpyDeviceToHost);

    double mse = 0.0;
    for (int i = 0; i < N; i++) {
        float dr = h_ar[i] - h_br[i];
        float dg = h_ag[i] - h_bg[i];
        float db = h_ab[i] - h_bb[i];
        mse += (dr*dr + dg*dg + db*db);
    }
    mse /= (3.0 * N);

    free(h_ar); free(h_ag); free(h_ab);
    free(h_br); free(h_bg); free(h_bb);

    return (float)mse;
}

// Single render pass 

void render_pass(
    const Gaussian2D*  d_proj,
    int                N,
    const Camera&      cam,
    Image&             output,
    void**             d_temp,
    size_t&            temp_bytes
) {
    SortedGaussians sorted = alloc_sorted(N);
    sort_by_depth(d_proj, N, sorted, d_temp, temp_bytes);

    int n_tiles = num_tiles(cam.width, cam.height);
    TileAssignment tiles = alloc_tile_assignment(sorted.count * 16, n_tiles);
    assign_tiles(d_proj, sorted, cam, tiles, d_temp, temp_bytes);

    rasterize(d_proj, tiles, output, cam);

    free_sorted(sorted);
    free_tile_assignment(tiles);
}


float time_render(
    const Gaussian2D*  d_proj,
    int                N,
    const Camera&      cam,
    Image&             output,
    void**             d_temp,
    size_t&            temp_bytes,
    int                num_frames
) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // warmup
    render_pass(d_proj, N, cam, output, d_temp, temp_bytes);
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int i = 0; i < num_frames; i++) {
        render_pass(d_proj, N, cam, output, d_temp, temp_bytes);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return (ms / num_frames);  
}


int main(int argc, char** argv) {
    if (argc < 2) {
        printf("Usage: %s <scene.ply> [width] [height]\n", argv[0]);
        printf("  --f32    run float32 baseline (default)\n");
        printf("  --polar  run polar variant\n");
        printf("  --both   run both and compute MSE\n");
        return 1;
    }

    const char* ply_path = argv[1];
    int width  = (argc > 2) ? atoi(argv[2]) : 1920;
    int height = (argc > 3) ? atoi(argv[3]) : 1080;

    bool run_f32   = true;
    bool run_polar = false;
    bool run_both  = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--polar") == 0) { run_f32=false; run_polar=true; }
        if (strcmp(argv[i], "--both")  == 0) { run_both=true; run_f32=true; run_polar=true; }
    }

    Camera cam = make_camera(width, height);

    void*  d_temp      = nullptr;
    size_t temp_bytes  = 0;

    Image img_f32   = alloc_image(width, height);
    Image img_polar = alloc_image(width, height);

    // float32 
    if (run_f32 || run_both) {
        printf("\n=== float32 baseline ===\n");

        GaussianSoA_f32 g_f32 = load_ply_f32(ply_path);

        Gaussian2D* d_proj_f32;
        cudaMalloc(&d_proj_f32, g_f32.N * sizeof(Gaussian2D));

        dim3 block(256);
        dim3 grid((g_f32.N + 255) / 256);
        project_gaussians_f32<<<grid, block>>>(g_f32, cam, d_proj_f32, g_f32.N);

        float ms = time_render(d_proj_f32, g_f32.N, cam,
                               img_f32, &d_temp, temp_bytes, 100);
        printf("avg frame time: %.2f ms  (%.1f FPS)\n", ms, 1000.0f/ms);

        save_ppm(img_f32, "output_f32.ppm");

        size_t vram = (size_t)g_f32.N * 52;
        printf("VRAM (Gaussians): %.1f MB\n", vram / (1024.0*1024.0));

        cudaFree(d_proj_f32);
        free_gaussians_f32(g_f32);
    }

    // polar variant 
    if (run_polar || run_both) {
        printf("\n=== polar variant ===\n");

        GaussianSoA_polar g_polar = load_ply_polar(ply_path);

        Gaussian2D* d_proj_polar;
        cudaMalloc(&d_proj_polar, g_polar.N * sizeof(Gaussian2D));

        dim3 block(256);
        dim3 grid((g_polar.N + 255) / 256);
        project_gaussians_polar<<<grid, block>>>(g_polar, cam, d_proj_polar, g_polar.N);

        float ms = time_render(d_proj_polar, g_polar.N, cam,
                               img_polar, &d_temp, temp_bytes, 100);
        printf("avg frame time: %.2f ms  (%.1f FPS)\n", ms, 1000.0f/ms);

        save_ppm(img_polar, "output_polar.ppm");

        size_t vram = (size_t)g_polar.N * 23;
        printf("VRAM (Gaussians): %.1f MB\n", vram / (1024.0*1024.0));

        cudaFree(d_proj_polar);
        free_gaussians_polar(g_polar);
    }

    // MSE comparison 
    if (run_both) {
        printf("\n=== MSE (polar vs float32) ===\n");
        float mse = compute_mse(img_f32, img_polar);
        float psnr = -10.0f * log10f(mse);
        printf("MSE:  %.6f\n", mse);
        printf("PSNR: %.2f dB\n", psnr);
    }

    if (d_temp) cudaFree(d_temp);
    free_image(img_f32);
    free_image(img_polar);

    return 0;
}
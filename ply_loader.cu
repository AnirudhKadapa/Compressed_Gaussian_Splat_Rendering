#include "ply_loader.cuh"
#include "covariance.cuh"
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>


struct RawGaussian {
    float x, y, z;          
    float nx, ny, nz;       
    float f_dc_0;           
    float f_dc_1;
    float f_dc_2;            
    float f_rest[45];        
    float opacity;           
    float scale_0;           
    float scale_1;           
    float scale_2;           
    float rot_0;             
    float rot_1;             
    float rot_2;             
    float rot_3;             
};


static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static int parse_ply_header(FILE* f) {
    char line[256];
    int N = 0;

    while (fgets(line, sizeof(line), f)) {
        // get number of Gaussians
        if (strncmp(line, "element vertex", 14) == 0) {
            sscanf(line, "element vertex %d", &N);
        }
        // stop at end of header
        if (strncmp(line, "end_header", 10) == 0) {
            break;
        }
    }
    return N;
}


static RawGaussian* read_ply_cpu(const char* filepath, int* out_N) {
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: could not open %s\n", filepath);
        return nullptr;
    }

    int N = parse_ply_header(f);
    if (N <= 0) {
        fprintf(stderr, "ERROR: could not parse N from header\n");
        fclose(f);
        return nullptr;
    }
    printf("Loading %d Gaussians from %s\n", N, filepath);

    RawGaussian* raw = (RawGaussian*)malloc(N * sizeof(RawGaussian));
    if (!raw) {
        fprintf(stderr, "ERROR: out of CPU memory\n");
        fclose(f);
        return nullptr;
    }

    size_t read = fread(raw, sizeof(RawGaussian), N, f);
    if ((int)read != N) {
        fprintf(stderr, "ERROR: expected %d rows, read %zu\n", N, read);
        free(raw);
        fclose(f);
        return nullptr;
    }

    fclose(f);
    *out_N = N;
    return raw;
}
 

GaussianSoA_f32 load_ply_f32(const char* filepath) {
    int N = 0;
    RawGaussian* raw = read_ply_cpu(filepath, &N);

    float* h_x       = (float*)malloc(N * sizeof(float));
    float* h_y       = (float*)malloc(N * sizeof(float));
    float* h_z       = (float*)malloc(N * sizeof(float));
    float* h_r       = (float*)malloc(N * sizeof(float));
    float* h_g       = (float*)malloc(N * sizeof(float));
    float* h_b       = (float*)malloc(N * sizeof(float));
    float* h_cov0    = (float*)malloc(N * sizeof(float));
    float* h_cov1    = (float*)malloc(N * sizeof(float));
    float* h_cov2    = (float*)malloc(N * sizeof(float));
    float* h_cov3    = (float*)malloc(N * sizeof(float));
    float* h_cov4    = (float*)malloc(N * sizeof(float));
    float* h_cov5    = (float*)malloc(N * sizeof(float));
    float* h_opacity = (float*)malloc(N * sizeof(float));

    for (int i = 0; i < N; i++) {
        RawGaussian& g = raw[i];

        h_x[i] = g.x;
        h_y[i] = g.y;
        h_z[i] = g.z;

        h_r[i] = g.f_dc_0 * 0.2820947918f + 0.5f;
        h_g[i] = g.f_dc_1 * 0.2820947918f + 0.5f;
        h_b[i] = g.f_dc_2 * 0.2820947918f + 0.5f;

        h_r[i] = fminf(1.0f, fmaxf(0.0f, h_r[i]));
        h_g[i] = fminf(1.0f, fmaxf(0.0f, h_g[i]));
        h_b[i] = fminf(1.0f, fmaxf(0.0f, h_b[i]));

        h_opacity[i] = sigmoid(g.opacity);

        float qw = g.rot_0, qx = g.rot_1;
        float qy = g.rot_2, qz = g.rot_3;

        float qlen = sqrtf(qw*qw + qx*qx + qy*qy + qz*qz);
        qw /= qlen; qx /= qlen; qy /= qlen; qz /= qlen;

        float sx = g.scale_0;
        float sy = g.scale_1;
        float sz = g.scale_2;

        float esx = expf(sx), esy = expf(sy), esz = expf(sz);

        float R00 = 1.0f - 2.0f*(qy*qy + qz*qz);
        float R01 = 2.0f*(qx*qy - qw*qz);
        float R02 = 2.0f*(qx*qz + qw*qy);
        float R10 = 2.0f*(qx*qy + qw*qz);
        float R11 = 1.0f - 2.0f*(qx*qx + qz*qz);
        float R12 = 2.0f*(qy*qz - qw*qx);
        float R20 = 2.0f*(qx*qz - qw*qy);
        float R21 = 2.0f*(qy*qz + qw*qx);
        float R22 = 1.0f - 2.0f*(qx*qx + qy*qy);

        float M00=R00*esx, M01=R01*esy, M02=R02*esz;
        float M10=R10*esx, M11=R11*esy, M12=R12*esz;
        float M20=R20*esx, M21=R21*esy, M22=R22*esz;

        h_cov0[i] = M00*M00 + M01*M01 + M02*M02;
        h_cov1[i] = M00*M10 + M01*M11 + M02*M12;
        h_cov2[i] = M00*M20 + M01*M21 + M02*M22;
        h_cov3[i] = M10*M10 + M11*M11 + M12*M12;
        h_cov4[i] = M10*M20 + M11*M21 + M12*M22;
        h_cov5[i] = M20*M20 + M21*M21 + M22*M22;
    }

    free(raw);

    GaussianSoA_f32 d = {};
    d.N = N;

    #define ALLOC_COPY_F32(field) \
        cudaMalloc(&d.field, N * sizeof(float)); \
        cudaMemcpy(d.field, h_##field, N * sizeof(float), cudaMemcpyHostToDevice); \
        free(h_##field);

    ALLOC_COPY_F32(x)
    ALLOC_COPY_F32(y)
    ALLOC_COPY_F32(z)
    ALLOC_COPY_F32(r)
    ALLOC_COPY_F32(g)
    ALLOC_COPY_F32(b)
    ALLOC_COPY_F32(cov0)
    ALLOC_COPY_F32(cov1)
    ALLOC_COPY_F32(cov2)
    ALLOC_COPY_F32(cov3)
    ALLOC_COPY_F32(cov4)
    ALLOC_COPY_F32(cov5)
    ALLOC_COPY_F32(opacity)

    #undef ALLOC_COPY_F32

    printf("float32 SoA loaded: %d Gaussians, %.1f MB on GPU\n",
           N, N * 52.0f / (1024*1024));
    return d;
}


GaussianSoA_polar load_ply_polar(const char* filepath) {
    int N = 0;
    RawGaussian* raw = read_ply_cpu(filepath, &N);

    half*    h_x      = (half*)malloc(N * sizeof(half));
    half*    h_y      = (half*)malloc(N * sizeof(half));
    half*    h_z      = (half*)malloc(N * sizeof(half));
    half*    h_r      = (half*)malloc(N * sizeof(half));
    half*    h_g      = (half*)malloc(N * sizeof(half));
    half*    h_b      = (half*)malloc(N * sizeof(half));
    half*    h_sx     = (half*)malloc(N * sizeof(half));
    half*    h_sy     = (half*)malloc(N * sizeof(half));
    half*    h_sz     = (half*)malloc(N * sizeof(half));
    int8_t*  h_theta1 = (int8_t*)malloc(N * sizeof(int8_t));
    int8_t*  h_theta2 = (int8_t*)malloc(N * sizeof(int8_t));
    int8_t*  h_theta3 = (int8_t*)malloc(N * sizeof(int8_t));
    half*    h_opacity= (half*)malloc(N * sizeof(half));

    for (int i = 0; i < N; i++) {
        RawGaussian& g = raw[i];

        h_x[i] = __float2half(g.x);
        h_y[i] = __float2half(g.y);
        h_z[i] = __float2half(g.z);

        float cr = fminf(1.0f, fmaxf(0.0f, g.f_dc_0 * 0.2820947918f + 0.5f));
        float cg = fminf(1.0f, fmaxf(0.0f, g.f_dc_1 * 0.2820947918f + 0.5f));
        float cb = fminf(1.0f, fmaxf(0.0f, g.f_dc_2 * 0.2820947918f + 0.5f));
        h_r[i] = __float2half(cr);
        h_g[i] = __float2half(cg);
        h_b[i] = __float2half(cb);

        h_sx[i] = __float2half(g.scale_0);
        h_sy[i] = __float2half(g.scale_1);
        h_sz[i] = __float2half(g.scale_2);

        h_opacity[i] = __float2half(sigmoid(g.opacity));

        float qw = g.rot_0, qx = g.rot_1;
        float qy = g.rot_2, qz = g.rot_3;
        float qlen = sqrtf(qw*qw + qx*qx + qy*qy + qz*qz);
        qw /= qlen; qx /= qlen; qy /= qlen; qz /= qlen;

        PolarAngles pa = quaternion_to_polar(qw, qx, qy, qz);
        h_theta1[i] = pa.theta1;
        h_theta2[i] = pa.theta2;
        h_theta3[i] = pa.theta3;
    }

    free(raw);

    GaussianSoA_polar d = {};
    d.N = N;

    #define ALLOC_COPY(field, type) \
        cudaMalloc(&d.field, N * sizeof(type)); \
        cudaMemcpy(d.field, h_##field, N * sizeof(type), cudaMemcpyHostToDevice); \
        free(h_##field);

    ALLOC_COPY(x,       half)
    ALLOC_COPY(y,       half)
    ALLOC_COPY(z,       half)
    ALLOC_COPY(r,       half)
    ALLOC_COPY(g,       half)
    ALLOC_COPY(b,       half)
    ALLOC_COPY(sx,      half)
    ALLOC_COPY(sy,      half)
    ALLOC_COPY(sz,      half)
    ALLOC_COPY(theta1,  int8_t)
    ALLOC_COPY(theta2,  int8_t)
    ALLOC_COPY(theta3,  int8_t)
    ALLOC_COPY(opacity, half)

    #undef ALLOC_COPY

    printf("polar SoA loaded: %d Gaussians, %.1f MB on GPU\n",
           N, N * 23.0f / (1024*1024));
    return d;
}

void free_gaussians_f32(GaussianSoA_f32& g) {
    cudaFree(g.x);     cudaFree(g.y);     cudaFree(g.z);
    cudaFree(g.r);     cudaFree(g.g);     cudaFree(g.b);
    cudaFree(g.cov0);  cudaFree(g.cov1);  cudaFree(g.cov2);
    cudaFree(g.cov3);  cudaFree(g.cov4);  cudaFree(g.cov5);
    cudaFree(g.opacity);
    g.N = 0;
}

void free_gaussians_polar(GaussianSoA_polar& g) {
    cudaFree(g.x);      cudaFree(g.y);      cudaFree(g.z);
    cudaFree(g.r);      cudaFree(g.g);      cudaFree(g.b);
    cudaFree(g.sx);     cudaFree(g.sy);     cudaFree(g.sz);
    cudaFree(g.theta1); cudaFree(g.theta2); cudaFree(g.theta3);
    cudaFree(g.opacity);
    g.N = 0;
}
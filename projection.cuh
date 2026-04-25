#pragma once
#include <cuda_runtime.h>

// Camera parameters 
struct Camera {
    float view[16];
    float fx, fy;       
    float cx, cy;       
    int width, height;  
    float near_plane;   
};

struct Gaussian2D {
    float x, y;         
    float depth;        
    float cov2d_0;
    float cov2d_1;
    float cov2d_2;      
    int bbox_xmin, bbox_xmax;
    int bbox_ymin, bbox_ymax;
    float r, g, b;
    float opacity;
    bool valid;
};


__device__ inline float3 transform_point(const float* view, float3 p) {
    return make_float3(
        view[0]*p.x + view[1]*p.y + view[2]*p.z  + view[3],
        view[4]*p.x + view[5]*p.y + view[6]*p.z  + view[7],
        view[8]*p.x + view[9]*p.y + view[10]*p.z + view[11]
    );
}


__device__ inline void project_covariance(
    float3 t,           
    float fx, float fy,
    const float* view,
    const float* cov3d, 
    float* cov2d        
) {
    float rz  = 1.0f / t.z;
    float rz2 = rz * rz;

    float J00 = fx * rz;
    float J02 = -fx * t.x * rz2;
    float J11 = fy * rz;
    float J12 = -fy * t.y * rz2;

    float W00=view[0], W01=view[1], W02=view[2];
    float W10=view[4], W11=view[5], W12=view[6];
    float W20=view[8], W21=view[9], W22=view[10];

    float T00 = J00*W00 + J02*W20;
    float T01 = J00*W01 + J02*W21;
    float T02 = J00*W02 + J02*W22;
    float T10 = J11*W10 + J12*W20;
    float T11 = J11*W11 + J12*W21;
    float T12 = J11*W12 + J12*W22;

    float c00=cov3d[0], c01=cov3d[1], c02=cov3d[2];
    float                c11=cov3d[3], c12=cov3d[4];
    float                               c22=cov3d[5];

    float S00 = T00*c00 + T01*c01 + T02*c02;
    float S01 = T00*c01 + T01*c11 + T02*c12;
    float S02 = T00*c02 + T01*c12 + T02*c22;
    float S10 = T10*c00 + T11*c01 + T12*c02;
    float S11 = T10*c01 + T11*c11 + T12*c12;
    float S12 = T10*c02 + T11*c12 + T12*c22;

    
    cov2d[0] = S00*T00 + S01*T01 + S02*T02;  
    cov2d[1] = S00*T10 + S01*T11 + S02*T12;  
    cov2d[2] = S10*T10 + S11*T11 + S12*T12;  

    cov2d[0] += 0.3f;
    cov2d[2] += 0.3f;
}

__device__ inline void compute_bbox(
    float x, float y,          
    float cov00, float cov11,  
    int width, int height,
    int* xmin, int* xmax,
    int* ymin, int* ymax
) {
    float radius_x = 3.0f * sqrtf(cov00);
    float radius_y = 3.0f * sqrtf(cov11);

    *xmin = max(0,      (int)(x - radius_x));
    *xmax = min(width,  (int)(x + radius_x + 1));
    *ymin = max(0,      (int)(y - radius_y));
    *ymax = min(height, (int)(y + radius_y + 1));
}
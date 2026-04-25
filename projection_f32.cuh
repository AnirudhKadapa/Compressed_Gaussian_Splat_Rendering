#pragma once
#include "projection.cuh"
#include "gaussian_f32.cuh"

__global__ void project_gaussians_f32(
    const GaussianSoA_f32 g,    
    const Camera cam,            
    Gaussian2D* out,             
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    out[idx].valid = false;

    float3 pos = make_float3(g.x[idx], g.y[idx], g.z[idx]);

    float3 t = transform_point(cam.view, pos);

    if (t.z <= cam.near_plane) return;

    float rz = 1.0f / t.z;
    float sx = cam.fx * t.x * rz + cam.cx;
    float sy = cam.fy * t.y * rz + cam.cy;

    if (sx < -50 || sx > cam.width  + 50 ||
        sy < -50 || sy > cam.height + 50) return;

    float cov3d[6] = {
        g.cov0[idx], g.cov1[idx], g.cov2[idx],
        g.cov3[idx], g.cov4[idx], g.cov5[idx]
    };

    float cov2d[3];
    project_covariance(t, cam.fx, cam.fy, cam.view, cov3d, cov2d);

    int xmin, xmax, ymin, ymax;
    compute_bbox(sx, sy, cov2d[0], cov2d[2],
                 cam.width, cam.height,
                 &xmin, &xmax, &ymin, &ymax);

    if (xmin >= xmax || ymin >= ymax) return;

    out[idx].x        = sx;
    out[idx].y        = sy;
    out[idx].depth    = t.z;
    out[idx].cov2d_0  = cov2d[0];
    out[idx].cov2d_1  = cov2d[1];
    out[idx].cov2d_2  = cov2d[2];
    out[idx].bbox_xmin = xmin;
    out[idx].bbox_xmax = xmax;
    out[idx].bbox_ymin = ymin;
    out[idx].bbox_ymax = ymax;
    out[idx].r         = g.r[idx];     
    out[idx].g         = g.g[idx];     
    out[idx].b         = g.b[idx];
    out[idx].opacity  = g.opacity[idx];
    out[idx].valid    = true;
}
#pragma once
#include "projection.cuh"
#include "gaussian_polar.cuh"
#include "covariance.cuh"

__global__ void project_gaussians_polar(
    const GaussianSoA_polar g,
    const Camera cam,            
    Gaussian2D* out,             
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    out[idx].valid = false;

    float3 pos = make_float3(
        __half2float(g.x[idx]),
        __half2float(g.y[idx]),
        __half2float(g.z[idx])
    );

    float3 t = transform_point(cam.view, pos);

    if (t.z <= cam.near_plane) return;

    float rz = 1.0f / t.z;
    float sx = cam.fx * t.x * rz + cam.cx;
    float sy = cam.fy * t.y * rz + cam.cy;

    if (sx < -50 || sx > cam.width  + 50 ||
        sy < -50 || sy > cam.height + 50) return;

    float4 q = polar_to_quaternion(
        g.theta1[idx],
        g.theta2[idx],
        g.theta3[idx]
    );

    float log_sx = __half2float(g.sx[idx]);
    float log_sy = __half2float(g.sy[idx]);
    float log_sz = __half2float(g.sz[idx]);

    float cov3d[6];
    reconstruct_covariance(q, log_sx, log_sy, log_sz, cov3d);

    float cov2d[3];
    project_covariance(t, cam.fx, cam.fy, cam.view, cov3d, cov2d);

    // compute bounding box
    int xmin, xmax, ymin, ymax;
    compute_bbox(sx, sy, cov2d[0], cov2d[2],
                 cam.width, cam.height,
                 &xmin, &xmax, &ymin, &ymax);

    if (xmin >= xmax || ymin >= ymax) return;

    out[idx].x         = sx;
    out[idx].y         = sy;
    out[idx].depth     = t.z;
    out[idx].cov2d_0   = cov2d[0];
    out[idx].cov2d_1   = cov2d[1];
    out[idx].cov2d_2   = cov2d[2];
    out[idx].bbox_xmin = xmin;
    out[idx].bbox_xmax = xmax;
    out[idx].bbox_ymin = ymin;
    out[idx].bbox_ymax = ymax;
    out[idx].r         = __half2float(g.r[idx]);   
    out[idx].g         = __half2float(g.g[idx]);   
    out[idx].b         = __half2float(g.b[idx]);
    out[idx].opacity   = __half2float(g.opacity[idx]);
    out[idx].valid     = true;
}
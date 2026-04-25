#pragma once

struct GaussianSoA_f32{
    float* x;
    float* y;
    float* z;
    
    float* r;
    float* g;
    float* b;

    float* cov0;
    float* cov1;
    float* cov2;
    float* cov3;
    float* cov4;
    float* cov5;

    float* opacity;

    int N;
};






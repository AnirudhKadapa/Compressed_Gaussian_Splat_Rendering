#pragma once

#include <cuda_fp16.h>
#include<stdint.h>

struct GaussianSoA_polar{
    half* x;
    half* y;
    half* z;
 
    half* r;
    half* g;
    half* b;

    half* sx;
    half* sy;
    half* sz;

    int8_t* theta1;
    int8_t* theta2;
    int8_t* theta3;

    half* opacity;

    int N;
};




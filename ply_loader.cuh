#pragma once
#include "gaussian_f32.cuh"
#include "gaussian_polar.cuh"

GaussianSoA_f32    load_ply_f32(const char* filepath);

GaussianSoA_polar  load_ply_polar(const char* filepath);

void free_gaussians_f32(GaussianSoA_f32& g);
void free_gaussians_polar(GaussianSoA_polar& g);
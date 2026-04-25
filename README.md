# Compressed Gaussian Splat Renderer

A CUDA renderer for 3D Gaussian Splatting (3DGS) with polar quaternion compression, built from scratch for CS 6260 Advanced Parallel Computations.

Two rendering variants are implemented and benchmarked side by side:

- **`f32`** — Float32 baseline: full precision, precomputed covariance (52 bytes/Gaussian)
- **`polar`** — Polar variant: float16 attributes + int8 rotation angles (23 bytes/Gaussian, **−55.8% VRAM**)

Tested on an NVIDIA RTX A5000 (sm_86) on scenes with 5–6 million Gaussians.

---

## Results

| Scene | f32 VRAM | Polar VRAM | f32 FPS | Polar FPS | PSNR |
|-------|----------|------------|---------|-----------|------|
| Garden (5.83M Gaussians) | 289.4 MB | 128.0 MB | 117.8 | 120.7 | 39.57 dB |
| Bicycle (6.13M Gaussians) | 304.1 MB | 134.5 MB | 146.6 | 150.5 | 44.88 dB |

Projection-stage bandwidth: 164.6 MB/frame (f32) → 94.2 MB/frame (polar), a **42.7% reduction**.  
PSNR > 30 dB is considered high quality. Both scenes are visually indistinguishable.

---

## Requirements

- CUDA 12.x
- CMake ≥ 3.18
- GPU: Ampere sm_86 (RTX A5000 / A4000 / 3090). Other Ampere/Ada cards work — change `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt`.


---

## Build

```bash
git clone https://github.com/yourusername/gaussian-renderer.git
cd gaussian-renderer
mkdir build && cd build
cmake ..
make -j$(nproc)
```

The binary is `build/renderer`.

---

## Usage

```bash
# Float32 baseline (default)
./renderer scene.ply

# Polar compressed variant
./renderer scene.ply --polar

# Run both variants, compute MSE/PSNR, save both images
./renderer scene.ply --both

# Custom resolution (default: 1920x1080)
./renderer scene.ply --both 1280 720
```

**Output files:**
- `output_f32.ppm` — float32 render
- `output_polar.ppm` — polar compressed render


---

## Scene Files

Pre-trained 3DGS `.ply` scenes can be downloaded from the original paper's project page:  
**https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/**

The loader expects the standard 3DGS `.ply` binary format (position, normals, SH coefficients, opacity, scale, rotation). The `RawGaussian` struct in `ply_loader.cu` maps directly to this layout.


---


### Compression (polar variant)

The polar variant stores each Gaussian in **23 bytes** instead of 52:

| Attribute | f32 baseline | Polar variant |
|-----------|-------------|---------------|
| Position (x,y,z) | 3× float32 = 12B | 3× float16 = 6B |
| Color (r,g,b) | 3× float32 = 12B | 3× float16 = 6B |
| Covariance (6 floats) | 6× float32 = 24B |  reconstructed on the fly |
| Log-scale (sx,sy,sz) | - | 3× float16 = 6B |
| Rotation (θ,φ,ψ) | - | 3× int8 = 3B |
| Opacity | 1× float32 = 4B | 1× float16 = 2B |
| **Total** | **52B** | **23B** |

**Polar quaternion encoding** (in `covariance.cuh`):

A unit quaternion `(w,x,y,z)` encodes a rotation of angle θ around axis `(ax,ay,az)`. The axis lives on a sphere, naturally described by two bounded angles. All three angles are quantized to int8 with no per-block scale factors needed:

```
θ = 2·arccos(w)          ∈ [0, π]    → int8 at π/127 ≈ 1.4° resolution
φ = arccos(az)           ∈ [0, π]    → int8 at π/127 ≈ 1.4° resolution  
ψ = atan2(ay,ax)→[0,2π)  ∈ [0, 2π)  → int8 at 2π/127 ≈ 2.8° resolution
```

In the projection kernel, dequantization uses `__sincosf` (one GPU instruction for sin+cos) to reconstruct the quaternion, then `reconstruct_covariance()` computes `Σ = R·S²·Rᵀ` entirely in registers.

### Memory Layout: Structure of Arrays

All attributes are stored as separate contiguous arrays (SoA), not interleaved per-Gaussian (AoS). When 32 threads read x-positions, they hit 32 consecutive floats = one 128-byte cache line fully utilized. AoS would waste ~92% of each cache line.


---

## Profiling with Nsight Compute

```bash
# Profile all kernels
sudo ncu --metrics sm__throughput,l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum \
    ./renderer scene.ply --both

# Profile just the rasterizer
sudo ncu --kernel-name rasterize_kernel \
    --metrics sm__throughput,l2__throughput \
    ./renderer scene.ply
```

Key finding: `rasterize_kernel` runs at **96% SM throughput** (compute-bound). The projection kernel runs at 9–12% SM throughput (bandwidth-bound) — which is why polar compression improves projection bandwidth by 42.7% but only moves overall FPS by ~2.5%.

---

## References

1. Kerbl, B., Kopanas, G., Leimkühler, T., Drettakis, G. (2023). [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/). ACM SIGGRAPH 2023.
2. Mildenhall, B. et al. (2020). [NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis](https://arxiv.org/abs/2003.08934). ECCV 2020.
3. Han, I. et al. (2025). [PolarQuant: Quantizing KV Caches with Polar Transformation](https://arxiv.org/abs/2502.02617). arXiv:2502.02617.
4. Ye, V. et al. (2025). [gsplat: An Open-Source Library for Gaussian Splatting](https://arxiv.org/abs/2409.06765). JMLR 26(34).
5. NVIDIA. [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide).
6. NVIDIA. [Nsight Compute CLI Documentation](https://docs.nvidia.com/nsight-compute/NsightComputeCli).

---



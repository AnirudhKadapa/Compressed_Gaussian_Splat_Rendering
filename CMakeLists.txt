cmake_minimum_required(VERSION 3.18)
project(gaussian_renderer CUDA CXX)

# require CUDA
find_package(CUDAToolkit REQUIRED)

# set CUDA architecture for A5000 (Ampere = sm_86)
set(CMAKE_CUDA_ARCHITECTURES 86)

# compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} \
    --extended-lambda \
    -O3 \
    --use_fast_math \
    -lineinfo")

# all source files
add_executable(renderer
    main.cu
    ply_loader.cu
    sort.cu
    tile.cu
    rasterize.cu
)

# include current directory so .cuh files are found
target_include_directories(renderer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# link CUDA libraries
target_link_libraries(renderer PRIVATE
    CUDA::cudart
    CUDA::cufft
)

# CUB comes with the CUDA toolkit, just needs the include path
target_include_directories(renderer PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
)
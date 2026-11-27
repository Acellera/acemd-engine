cmake_minimum_required(VERSION 3.24)
project(acemd5 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Turing .. Hopper by default; override with -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
endif()

find_package(CUDAToolkit REQUIRED)

# The engine as a shared library with a C API (src/capi.h), loaded by python/acemd_engine through ctypes
add_library(acemd5 SHARED
  src/capi.cpp
  src/log.cpp
  src/engine_input.cpp
  src/restraints.cu
  src/io.cpp
  src/bonded.cu
  src/nonbonded.cu
  src/pme.cu
  src/prolate.cpp
  src/bcc_design.cpp
  src/disp_pme.cu
  src/gb.cu
  src/bcc_ortho.cpp
  src/constraints.cu
  src/integrator.cu
  src/simulation.cu
)

set_target_properties(acemd5 PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_RUNTIME_LIBRARY Static)
target_compile_options(acemd5 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo --expt-relaxed-constexpr>
)
target_link_libraries(acemd5 PRIVATE CUDA::cudart_static CUDA::cufft)

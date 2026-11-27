#!/bin/bash
# Build the engine library: build/libacemd5.so (loaded by the acemd_engine Python package).  CUDA_ARCHITECTURES selects the GPU generations (default 89 = Ada).
set -euo pipefail
cd "$(dirname "$0")"
arch="${CUDA_ARCHITECTURES:-89}"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build build --parallel "${JOBS:-8}"
echo "engine: $(pwd)/build/libacemd5.so"

#!/bin/bash
# Build patched llama.cpp for Maxwell (sm_52) inside NVIDIA's CUDA 12.9 container (CUDA 13 dropped sm_5x).
# Usage: ./build-sm52.sh /path/to/llama.cpp   (a checkout of v1.1.1 with the patch applied)
# Output: ./out/ with llama-server, llama-cli, llama-bench, test-backend-ops and the CUDA runtime libs beside them.
set -euo pipefail
SRC=$(cd "${1:?path to llama.cpp}" && pwd); OUT=$(pwd)/out; mkdir -p "$OUT"
docker run --rm -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -v "$SRC:/src:ro" -v "$OUT:/out" \
  nvidia/cuda:12.9.1-devel-ubuntu24.04 bash -c '
set -e
apt-get update -qq && apt-get install -y -qq cmake git >/dev/null
cmake -S /src -B /tmp/b -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=52 -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_RPATH=\$ORIGIN" -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON >/dev/null
cmake --build /tmp/b -j"$(nproc)" --target llama-server llama-cli llama-bench test-backend-ops
cp -a /tmp/b/bin/* /out/
cp -aL /usr/local/cuda/lib64/libcudart.so.12 /usr/local/cuda/lib64/libcublas.so.12 /usr/local/cuda/lib64/libcublasLt.so.12 /out/
chown -R "$HOST_UID:$HOST_GID" /out'
echo "built into $OUT"

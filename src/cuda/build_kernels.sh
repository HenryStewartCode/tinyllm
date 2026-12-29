#!/usr/bin/env bash
# Regenerate kernels.ptx with CUDA 11.8. Newer nvcc versions can raise the PTX version
# (and the minimum driver) even when the target stays sm_80.
set -euo pipefail
cd "$(dirname "$0")"

for tool in nvcc ptxas; do
    if ! "$tool" --version | grep -q 'release 11\.8, V11\.8\.89$'; then
        echo "Expected $tool 11.8.89. Put the CUDA 11.8 toolkit's bin directory first on PATH." >&2
        exit 1
    fi
done

tmp=$(mktemp -d .build_kernels.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
nvcc --ptx -arch=sm_80 -O3 --std=c++17 kernels.cu -o "$tmp/kernels.ptx"
ptxas --gpu-name sm_86 "$tmp/kernels.ptx" -o "$tmp/kernels.cubin"
mv "$tmp/kernels.ptx" kernels.ptx
echo "kernels.ptx: $(wc -c < kernels.ptx) bytes"

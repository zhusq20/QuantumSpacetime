#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
nvcc -O3 --shared -Xcompiler -fPIC -arch=sm_90 --maxrregcount 56 -o anonymous.so anonymous.cu

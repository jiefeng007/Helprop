#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
jobs=${HELPROP_BUILD_JOBS:-2}
prefix=${HELPROP_EXTERN_INSTALL_DIR:-"$PWD/extern"}
reuse=ON
if [[ ${1:-} == --build-deps ]]; then
  reuse=OFF
  [[ "$prefix" == "$PWD/extern" ]] || { echo 'Build new dependencies inside this package only'; exit 1; }
else
  [[ -f "$prefix/include/rfl.hpp" && -f "$prefix/include/libbson-1.0/bson/bson.h" ]] || { echo 'Set HELPROP_EXTERN_INSTALL_DIR or use --build-deps'; exit 1; }
fi
[[ ! -e build_cpu && ! -e HelProp && ! -e lib/libhelprop.so ]] || { echo 'Use a fresh extraction to avoid stale binaries'; exit 1; }
cmake -S . -B build_cpu -DCMAKE_BUILD_TYPE=Release -DHELPROP_REUSE_EXTERN="$reuse" \
 -DCMAKE_CXX_FLAGS_RELEASE="-O2" \
 -DNLOPT_ROOT="${NLOPT_ROOT:-${CONDA_PREFIX:-}}" -DHELPROP_EXTERN_INSTALL_DIR="$prefix" -DHELPROP_BUILD_JOBS="$jobs"
cmake --build build_cpu --target HelProp KinematicsTest ParticleTest IOTest --parallel "$jobs"
cp -L "$prefix/lib/libbson-1.0.so.0" lib/
ctest --test-dir build_cpu --output-on-failure
bash scripts/verify_solver.sh

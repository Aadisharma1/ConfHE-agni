#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CONDA_PREFIX:?Activate a dedicated conda environment first}"
export CMAKE_PREFIX_PATH="$CONDA_PREFIX:$HOME/.local"
export PATH="$CONDA_PREFIX/bin:$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/.local/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GIT_TERMINAL_PROMPT=0 PIP_NO_INPUT=1
[[ "$(uname -sm)" == 'Linux x86_64' ]] || exit 2
prefix="$HOME/.local"
mkdir -p "$prefix" build
deps=()
missing=0
for cmd in cmake ninja g++ openssl git; do
    if ! command -v "$cmd" >/dev/null; then
        missing=1
        case "$cmd" in
            g++) deps+=(gxx_linux-64) ;;
            git) deps+=(git) ;;
        esac
    fi
done
headers() {
    printf '#include <openssl/ssl.h>\n#include <gmp.h>\n#include <boost/version.hpp>\n' |
        "${CXX:-g++}" -isystem "$CONDA_PREFIX/include" -E -x c++ - >/dev/null
}
if (( missing )) || ! headers; then
    "${CONDA_EXE:-conda}" install --yes -p "$CONDA_PREFIX" --override-channels -c conda-forge cmake ninja gmp openssl boost-cpp "${deps[@]}"
fi
# Conda compiler activation may only provide target-prefixed executables.
if ! command -v g++ >/dev/null; then
    export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
    export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
    [[ -x "$CXX" && -x "$CC" ]] || { echo 'Missing Conda C/C++ compiler pair'; exit 2; }
fi
for cmd in cmake ninja "${CXX:-g++}" openssl git; do command -v "$cmd"; done
headers
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0+cu128 torchvision==0.25.0+cu128
python -m pip install -r requirements.txt
python -c 'from src.resources import verify_cuda; verify_cuda()'
jobs=${BUILD_JOBS:-2}
[[ "$jobs" =~ ^[12]$ ]] || exit 2
fetch() {
    local repo=$1 tag=$2 rev=$3 src="build/${1##*/}"
    if [[ ! -d "$src/.git" ]]; then
        git clone --recurse-submodules --shallow-submodules --depth 1 --branch "$tag" "https://github.com/$repo.git" "$src"
    fi
    [[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || { echo "Wrong revision in $src"; exit 3; }
    git -C "$src" diff --exit-code HEAD
    git -C "$src" submodule update --init --recursive --depth 1
}
fetch openfheorg/openfhe-development v1.6.1 b59e1f291965f14fbee5172cd83a20f5b856204f
fetch emp-toolkit/emp-tool 0.3.0 11093a7d2160e7e7a4dcae3ffd9e6935bf2b8c1c
fetch emp-toolkit/emp-ot 0.3.0 52b32c8371c09c1567e3d650c0f0adfbb229a270
fetch emp-toolkit/emp-sh2pc 0.3.0 1fd0101e77c1dc008ab07288ec49c62fa0c5546c
flags=(-G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$prefix" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)
cmake -S build/openfhe-development -B build/openfhe "${flags[@]}" \
    -DBUILD_EXAMPLES=OFF -DBUILD_UNITTESTS=OFF -DBUILD_BENCHMARKS=OFF \
    -DNATIVE_SIZE=64 -DWITH_NATIVEOPT=ON -DWITH_OPENMP=OFF -DGIT_SUBMOD_AUTO=OFF
cmake --build build/openfhe --parallel "$jobs"
cmake --install build/openfhe
for lib in emp-tool emp-ot emp-sh2pc; do
    cmake -S "build/$lib" -B "build/$lib-build" "${flags[@]}" -DCRYPTO_IN_CIRCUIT=OFF
    if [[ "$lib" == emp-tool ]]; then
        cmake --build "build/$lib-build" --target emp-tool --parallel "$jobs"
    fi
    cmake --install "build/$lib-build"
done
cmake -S fhe/confhe_quantile -B build/protocol "${flags[@]}" \
    "-DOpenFHE_DIR=$prefix/lib/OpenFHE" "-DEMP_INCLUDE=$prefix/include" "-DEMP_LIB=$prefix/lib/libemp-tool.so"
cmake --build build/protocol --parallel "$jobs"
cmake --install build/protocol
python scripts/build_manifest.py
python -m src.serial --smoke-test

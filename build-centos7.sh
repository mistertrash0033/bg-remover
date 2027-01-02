#!/bin/bash
# BG Remover v0.8.0 - CentOS 7 / GLIBC 2.17 compatible build target
# Target architecture: Linux x86_64

set -Eeuo pipefail
set -x

WORK="/tmp/bg-remover-build"
DIST="/work/artifact"
SOURCE_DIR="$WORK/source"
OPENCV_BUILD="$WORK/opencv-build"
OPENCV_PREFIX="/opt/opencv-static"
ORT_PREFIX="/opt/onnxruntime"
ORT_VERSION="1.16.3"
OPENCV_VERSION="4.10.0"

trap 'echo "BUILD FAILED at line $LINENO" >&2' ERR

# Enable devtoolset if the manylinux image provides it.
if [ -f /opt/rh/devtoolset-10/enable ]; then
    export MANPATH="${MANPATH:-}"
    source /opt/rh/devtoolset-10/enable
fi

# The manylinux2014 image may not have wget installed.
if command -v yum >/dev/null 2>&1; then
    yum install -y wget unzip zlib-devel binutils file
elif command -v dnf >/dev/null 2>&1; then
    dnf install -y wget unzip zlib-devel binutils file
else
    echo "Neither yum nor dnf is available to install build tools." >&2
    exit 1
fi

command -v wget
command -v g++
command -v pkg-config

# manylinux2014 provides Python 3.11 under /opt/python.
export PATH="/opt/python/cp311-cp311/bin:$PATH"
python3.11 -m pip install --disable-pip-version-check cmake==3.27.9 ninja==1.11.1.1
cmake --version
ninja --version

# Start from clean build and output directories.
rm -rf "$WORK" "$DIST" "$OPENCV_PREFIX" "$ORT_PREFIX"
mkdir -p "$SOURCE_DIR" "$DIST"
cd "$WORK"

# 1. Download BG Remover v0.8.0 source.
wget -O bg-remover.tar.gz \
    https://codeload.github.com/artisan-build/bg-remover/tar.gz/refs/tags/v0.8.0
tar -xzf bg-remover.tar.gz --strip-components=1 -C "$SOURCE_DIR"
test -f "$SOURCE_DIR/src/bg-remover.cpp"

# 2. Download and install ONNX Runtime 1.16.3.
wget -O onnxruntime.tgz \
    "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz"
tar -xzf onnxruntime.tgz
ORT_SOURCE="$WORK/onnxruntime-linux-x64-${ORT_VERSION}"
mkdir -p "$ORT_PREFIX/include/onnxruntime" "$ORT_PREFIX/lib"

# Source includes <onnxruntime/onnxruntime_cxx_api.h>, so preserve this folder level.
cp -a "$ORT_SOURCE/include/." "$ORT_PREFIX/include/onnxruntime/"
cp -a "$ORT_SOURCE/lib/." "$ORT_PREFIX/lib/"
test -f "$ORT_PREFIX/include/onnxruntime/onnxruntime_cxx_api.h"
test -f "$ORT_PREFIX/include/onnxruntime/onnxruntime_c_api.h"
test -f "$ORT_PREFIX/lib/libonnxruntime.so.${ORT_VERSION}"
test -e "$ORT_PREFIX/lib/libonnxruntime.so"

# 3. Download and build OpenCV 4.10.0 as static libraries.
wget -O opencv.zip \
    "https://github.com/opencv/opencv/archive/${OPENCV_VERSION}.zip"
unzip -q opencv.zip

cmake -S "$WORK/opencv-${OPENCV_VERSION}" -B "$OPENCV_BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$OPENCV_PREFIX" \
    -DCMAKE_INSTALL_LIBDIR=lib \
    -DBUILD_SHARED_LIBS=OFF \
    -DBUILD_LIST=core,imgcodecs,imgproc \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_opencv_apps=OFF \
    -DBUILD_PERF_TESTS=OFF \
    -DBUILD_TESTS=OFF \
    -DBUILD_DOCS=OFF \
    -DOPENCV_GENERATE_PKGCONFIG=ON \
    -DOPENCV_ENABLE_NONFREE=OFF \
    -DWITH_FFMPEG=OFF \
    -DWITH_GSTREAMER=OFF \
    -DWITH_GTK=OFF \
    -DWITH_OPENEXR=OFF \
    -DWITH_WEBP=OFF \
    -DWITH_TIFF=OFF \
    -DWITH_JASPER=OFF \
    -DWITH_OPENJPEG=OFF \
    -DWITH_PROTOBUF=OFF \
    -DBUILD_JPEG=ON \
    -DBUILD_PNG=ON \
    -DBUILD_ZLIB=ON

cmake --build "$OPENCV_BUILD" --parallel 2
cmake --install "$OPENCV_BUILD"

OPENCV_INCLUDE="$OPENCV_PREFIX/include/opencv4"
test -f "$OPENCV_INCLUDE/opencv2/opencv.hpp"
test -f "$OPENCV_PREFIX/lib/libopencv_core.a"
test -f "$OPENCV_PREFIX/lib/libopencv_imgproc.a"
test -f "$OPENCV_PREFIX/lib/libopencv_imgcodecs.a"

PC_FILE="$(find "$OPENCV_PREFIX" -name opencv4.pc -print -quit)"
if [ -z "$PC_FILE" ]; then
    echo "OpenCV opencv4.pc was not generated." >&2
    find "$OPENCV_PREFIX" -name '*.pc' -print
    exit 1
fi
export PKG_CONFIG_PATH="$(dirname "$PC_FILE")"
pkg-config --modversion opencv4
OPENCV_CFLAGS="$(pkg-config --cflags opencv4)"
OPENCV_LIBS="$(pkg-config --libs --static opencv4)"

# 4. Copy the versioned ONNX Runtime library next to the executable.
# The copied filename matches the SONAME expected by the dynamic loader.
cp -L "$ORT_PREFIX/lib/libonnxruntime.so.${ORT_VERSION}" "$DIST/libonnxruntime.so.1"

# 5. Compile BG Remover.
cd "$SOURCE_DIR"
g++ -std=c++14 -O3 -Wall -DWITH_ML \
    $OPENCV_CFLAGS \
    -I"$ORT_PREFIX/include" \
    src/bg-remover.cpp \
    -o "$DIST/bg-remover-centos7-x86_64" \
    $OPENCV_LIBS \
    -L"$ORT_PREFIX/lib" -lonnxruntime \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,--enable-new-dtags \
    -static-libstdc++ -static-libgcc \
    -ldl -lpthread -lm

chmod +x "$DIST/bg-remover-centos7-x86_64"

# 6. Inspect artifacts and their runtime dependencies.
echo "========== OUTPUT FILES =========="
ls -lh "$DIST"
file "$DIST/bg-remover-centos7-x86_64" "$DIST/libonnxruntime.so.1"

echo "========== EXECUTABLE GLIBC SYMBOLS =========="
readelf --version-info "$DIST/bg-remover-centos7-x86_64" | grep -o 'GLIBC_[0-9.]*' | sort -Vu || true

echo "========== ONNX RUNTIME GLIBC SYMBOLS =========="
readelf --version-info "$DIST/libonnxruntime.so.1" | grep -o 'GLIBC_[0-9.]*' | sort -Vu || true

echo "========== ONNX RUNTIME GLIBCXX SYMBOLS =========="
readelf --version-info "$DIST/libonnxruntime.so.1" | grep -o 'GLIBCXX_[0-9.]*' | sort -Vu || true
echo "========== ONNX RUNTIME CXXABI SYMBOLS =========="
readelf --version-info "$DIST/libonnxruntime.so.1" | grep -o 'CXXABI_[0-9.]*' | sort -Vu || true

# The target cPanel host reported GLIBC 2.17 and GLIBCXX_3.4.19.
# Fail rather than publish a binary requiring newer symbol versions.
MAX_GLIBC="$(readelf --version-info "$DIST/bg-remover-centos7-x86_64" "$DIST/libonnxruntime.so.1" | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -n 1 || true)"
if [ -n "$MAX_GLIBC" ] && [ "$(printf '%s\n' "$MAX_GLIBC" GLIBC_2.17 | sort -V | tail -n 1)" = "$MAX_GLIBC" ] && [ "$MAX_GLIBC" != "GLIBC_2.17" ]; then
    echo "GLIBC requirement exceeds 2.17: $MAX_GLIBC" >&2
    exit 1
fi

MAX_GLIBCXX="$(readelf --version-info "$DIST/bg-remover-centos7-x86_64" "$DIST/libonnxruntime.so.1" | grep -o 'GLIBCXX_[0-9.]*' | sort -Vu | tail -n 1 || true)"
if [ -n "$MAX_GLIBCXX" ] && [ "$(printf '%s\n' "$MAX_GLIBCXX" GLIBCXX_3.4.19 | sort -V | tail -n 1)" = "$MAX_GLIBCXX" ] && [ "$MAX_GLIBCXX" != "GLIBCXX_3.4.19" ]; then
    echo "GLIBCXX requirement exceeds server support (3.4.19): $MAX_GLIBCXX" >&2
    exit 1
fi

echo "========== EXECUTABLE LDD =========="
ldd "$DIST/bg-remover-centos7-x86_64"
echo "========== ONNX RUNTIME LDD =========="
ldd "$DIST/libonnxruntime.so.1"

if ldd "$DIST/bg-remover-centos7-x86_64" | grep -q 'not found'; then
    echo "Executable has unresolved shared-library dependencies." >&2
    exit 1
fi
if ldd "$DIST/libonnxruntime.so.1" | grep -q 'not found'; then
    echo "ONNX Runtime has unresolved shared-library dependencies." >&2
    exit 1
fi

# 7. Test that the executable starts with the co-located ONNX library.
LD_LIBRARY_PATH="$DIST" "$DIST/bg-remover-centos7-x86_64" --help

echo "BUILD AND BASIC CLI TEST COMPLETED."

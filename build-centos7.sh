
#!/bin/bash

# ==========================================================
# BG Remover - CentOS 7 / GLIBC 2.17 Build
# Target: Linux x86_64
# OpenCV: 4.10.0 (Static)
# ONNX Runtime: 1.16.3
# ==========================================================

set -exo pipefail

WORK="/tmp/bg-remover-build"
DIST="/work/artifact"

SOURCE_DIR="$WORK/source"
OPENCV_DIR="$WORK/opencv-4.10.0"
OPENCV_BUILD="$WORK/opencv-build"
OPENCV_PREFIX="/opt/opencv-static"

ORT_VERSION="1.16.3"
OPENCV_VERSION="4.10.0"

# ----------------------------------------------------------
# 1. Enable GCC 10 without MANPATH unbound-variable failure
# ----------------------------------------------------------

if [ -f /opt/rh/devtoolset-10/enable ]; then
    export MANPATH="${MANPATH:-}"
    source /opt/rh/devtoolset-10/enable
fi

echo "Compiler version:"
g++ --version

echo "GLIBC version:"
ldd --version

# ----------------------------------------------------------
# 2. Install build dependencies
# ----------------------------------------------------------

yum install -y \
    wget \
    unzip \
    tar \
    make \
    pkgconfig \
    zlib-devel \
    binutils \
    file

# ----------------------------------------------------------
# 3. Install CMake and Ninja
# ----------------------------------------------------------

export PATH="/opt/python/cp311-cp311/bin:$PATH"

python3.11 -m pip install --upgrade pip
python3.11 -m pip install cmake==3.27.9 ninja==1.11.1.1

cmake --version
ninja --version

# ----------------------------------------------------------
# 4. Create clean build directories
# ----------------------------------------------------------

rm -rf "$WORK"
rm -rf "$OPENCV_PREFIX"
rm -rf "$DIST"

mkdir -p "$SOURCE_DIR"
mkdir -p "$DIST"

# ----------------------------------------------------------
# 5. Download BG Remover source
# ----------------------------------------------------------

cd "$WORK"

wget -O bg-remover.tar.gz \
    https://codeload.github.com/artisan-build/bg-remover/tar.gz/refs/tags/v0.8.0

tar -xzf bg-remover.tar.gz \
    --strip-components=1 \
    -C "$SOURCE_DIR"

cd "$SOURCE_DIR"

test -f src/bg-remover.cpp

echo "BG Remover source downloaded successfully."

# ----------------------------------------------------------
# 6. Download ONNX Runtime 1.16.3
# ----------------------------------------------------------

cd "$WORK"

wget -O onnxruntime.tgz \
    "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz"

tar -xzf onnxruntime.tgz

ORT_SOURCE="$WORK/onnxruntime-linux-x64-${ORT_VERSION}"
ORT_PREFIX="/opt/onnxruntime"

rm -rf "$ORT_PREFIX"

mkdir -p "$ORT_PREFIX/include"
mkdir -p "$ORT_PREFIX/lib"

cp -r "$ORT_SOURCE/include/"* "$ORT_PREFIX/include/"
cp -r "$ORT_SOURCE/lib/"* "$ORT_PREFIX/lib/"

test -f "$ORT_PREFIX/include/onnxruntime_cxx_api.h"
test -f "$ORT_PREFIX/lib/libonnxruntime.so.${ORT_VERSION}"

echo "ONNX Runtime installed."

# ----------------------------------------------------------
# 7. Download OpenCV 4.10.0
# ----------------------------------------------------------

cd "$WORK"

wget -O opencv.zip \
    "https://github.com/opencv/opencv/archive/${OPENCV_VERSION}.zip"

unzip -q opencv.zip

# ----------------------------------------------------------
# 8. Configure OpenCV static build
# ----------------------------------------------------------

cmake -S "$WORK/opencv-${OPENCV_VERSION}" \
      -B "$OPENCV_BUILD" \
      -G Ninja \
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

# ----------------------------------------------------------
# 9. Compile and install OpenCV
# ----------------------------------------------------------

cmake --build "$OPENCV_BUILD" --parallel 2

cmake --install "$OPENCV_BUILD"

echo "OpenCV installation completed."

# ----------------------------------------------------------
# 10. Locate OpenCV headers
# ----------------------------------------------------------

OPENCV_INCLUDE="$OPENCV_PREFIX/include/opencv4"

if [ ! -f "$OPENCV_INCLUDE/opencv2/opencv.hpp" ]; then
    echo "ERROR: OpenCV header not found."
    find "$OPENCV_PREFIX" -name opencv.hpp
    exit 1
fi

echo "OpenCV include directory:"
echo "$OPENCV_INCLUDE"

# ----------------------------------------------------------
# 11. Locate OpenCV libraries
# ----------------------------------------------------------

OPENCV_LIB="$OPENCV_PREFIX/lib"

if [ ! -f "$OPENCV_LIB/libopencv_core.a" ]; then
    echo "ERROR: OpenCV static libraries not found."
    find "$OPENCV_PREFIX" -name "libopencv_core*"
    exit 1
fi

echo "OpenCV library directory:"
echo "$OPENCV_LIB"

# ----------------------------------------------------------
# 12. Locate OpenCV pkg-config file
# ----------------------------------------------------------

PC_FILE=$(find "$OPENCV_PREFIX" -name "opencv4.pc" -print -quit)

if [ -z "$PC_FILE" ]; then
    echo "ERROR: opencv4.pc was not generated."
    find "$OPENCV_PREFIX" -name "*.pc"
    exit 1
fi

export PKG_CONFIG_PATH="$(dirname "$PC_FILE")"

echo "OpenCV pkg-config file:"
echo "$PC_FILE"

pkg-config --modversion opencv4

# ----------------------------------------------------------
# 13. Prepare ONNX Runtime shared library
# ----------------------------------------------------------

cp -L \
    "$ORT_PREFIX/lib/libonnxruntime.so.${ORT_VERSION}" \
    "$DIST/libonnxruntime.so.1"

# ----------------------------------------------------------
# 14. Compile BG Remover
# ----------------------------------------------------------

cd "$SOURCE_DIR"

echo "Starting BG Remover compilation..."

OPENCV_CFLAGS=$(pkg-config --cflags opencv4)
OPENCV_LIBS=$(pkg-config --libs --static opencv4)

g++ \
    -std=c++14 \
    -O3 \
    -Wall \
    -DWITH_ML \
    $OPENCV_CFLAGS \
    -I"$ORT_PREFIX/include" \
    src/bg-remover.cpp \
    -o "$DIST/bg-remover-centos7-x86_64" \
    $OPENCV_LIBS \
    -L"$DIST" \
    -lonnxruntime \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,--enable-new-dtags \
    -static-libstdc++ \
    -static-libgcc \
    -ldl \
    -lpthread \
    -lm

# ----------------------------------------------------------
# 15. Make executable
# ----------------------------------------------------------

chmod +x "$DIST/bg-remover-centos7-x86_64"

# ----------------------------------------------------------
# 16. Verify output files
# ----------------------------------------------------------

echo "=========================================="
echo "BUILD OUTPUT"
echo "=========================================="

ls -lh "$DIST"

file "$DIST/bg-remover-centos7-x86_64"

echo "=========================================="
echo "DYNAMIC LIBRARY CHECK"
echo "=========================================="

ldd "$DIST/bg-remover-centos7-x86_64"

echo "=========================================="
echo "GLIBC SYMBOL CHECK"
echo "=========================================="

readelf --version-info "$DIST/bg-remover-centos7-x86_64" | grep GLIBC_ || true

echo "=========================================="
echo "BUILD COMPLETED"
echo "=========================================="


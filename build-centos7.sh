
#!/bin/bash
set -euxo pipefail

# ------------------------------------------------
# CentOS 7 / GLIBC 2.17 compatible build
# ------------------------------------------------

WORK=/tmp/bg-build
DIST=/work/artifact

mkdir -p "$WORK" "$DIST"
cd "$WORK"

# Install build dependencies
yum install -y wget unzip zlib-devel

# Enable newer compiler from manylinux2014
if [ -f /opt/rh/devtoolset-10/enable ]; then
    source /opt/rh/devtoolset-10/enable
fi

echo "Compiler:"
g++ --version

# Check compiler
GCC_VERSION=$(g++ -dumpversion | cut -d. -f1)

if [ -f /opt/rh/devtoolset-10/enable ]; then

    export MANPATH="${MANPATH:-}"

    source /opt/rh/devtoolset-10/enable

fi

# Install CMake and Ninja
PYTHON=/opt/python/cp311-cp311/bin/python

"$PYTHON" -m pip install cmake==3.27.9 ninja==1.11.1.1

export PATH="/opt/python/cp311-cp311/bin:$PATH"

# ------------------------------------------------
# Download bg-remover source v0.8.0
# ------------------------------------------------

wget -q https://codeload.github.com/artisan-build/bg-remover/tar.gz/refs/tags/v0.8.0 \
    -O source.tar.gz

tar -xzf source.tar.gz

cd bg-remover-0.8.0

# ------------------------------------------------
# Download compatible ONNX Runtime 1.16.3
# ------------------------------------------------

wget -q https://github.com/microsoft/onnxruntime/releases/download/v1.16.3/onnxruntime-linux-x64-1.16.3.tgz \
    -O onnxruntime.tgz

tar -xzf onnxruntime.tgz

mkdir -p /opt/onnxruntime/include
mkdir -p /opt/onnxruntime/lib

cp -r onnxruntime-linux-x64-1.16.3/include/* \
    /opt/onnxruntime/include/

cp -r onnxruntime-linux-x64-1.16.3/lib/* \
    /opt/onnxruntime/lib/

# Create library links
cd /opt/onnxruntime/lib

ln -sf libonnxruntime.so.1.16.3 libonnxruntime.so.1
ln -sf libonnxruntime.so.1 libonnxruntime.so

cd "$WORK/bg-remover-0.8.0"

# ------------------------------------------------
# Build OpenCV 4.10 statically
# ------------------------------------------------

wget -q https://github.com/opencv/opencv/archive/4.10.0.zip \
    -O opencv.zip

unzip -q opencv.zip

cmake -S opencv-4.10.0 -B opencv-build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX=/opt/opencv-static \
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

cmake --build opencv-build --parallel 2

cmake --install opencv-build

# ------------------------------------------------
# Compile bg-remover
# ------------------------------------------------

mkdir -p "$DIST"

g++ -std=c++14 -O3 -Wall -DWITH_ML \
    -I/opt/onnxruntime/include \
    src/bg-remover.cpp \
    -o "$DIST/bg-remover-centos7-x86_64" \
    $(PKG_CONFIG_PATH=/opt/opencv-static/lib/pkgconfig \
      pkg-config --cflags --libs --static opencv4) \
    -L/opt/onnxruntime/lib \
    -lonnxruntime \
    -Wl,-rpath,'$ORIGIN' \
    -Wl,--enable-new-dtags \
    -static-libstdc++ \
    -static-libgcc \
    -ldl -lpthread -lm

strip "$DIST/bg-remover-centos7-x86_64"

# ------------------------------------------------
# Copy ONNX Runtime
# ------------------------------------------------

cp -L /opt/onnxruntime/lib/libonnxruntime.so.1.16.3 \
    "$DIST/libonnxruntime.so.1"

chmod 755 "$DIST/bg-remover-centos7-x86_64"

# ------------------------------------------------
# Verify compatibility
# ------------------------------------------------

echo "===== Binary dependencies ====="

LD_LIBRARY_PATH="$DIST" \
    ldd "$DIST/bg-remover-centos7-x86_64"

echo "===== Maximum GLIBC version ====="

readelf --version-info "$DIST/bg-remover-centos7-x86_64" \
    | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1

echo "===== ONNX GLIBC version ====="

readelf --version-info "$DIST/libonnxruntime.so.1" \
    | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1

echo "===== Build completed ====="

#!/bin/bash
# ==========================================================
# BG Remover v0.8.0 - CentOS 7 / GLIBC 2.17 compatible U2NetP build
# Target: Linux x86_64
# OpenCV: 4.10.0 (static)
# ONNX Runtime: 1.16.3 (shared, co-located with executable)
# ==========================================================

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

# The ONNX Runtime ELF SONAME is versioned. The executable needs this
# exact filename beside it at runtime.
ORT_RUNTIME_NAME="libonnxruntime.so.${ORT_VERSION}"
ORT_RUNTIME="$DIST/$ORT_RUNTIME_NAME"

trap 'status=$?; echo "BUILD FAILED (exit $status) at line $LINENO" >&2; exit "$status"' ERR

# ----------------------------------------------------------
# 1. Enable devtoolset when available
# ----------------------------------------------------------

if [ -f /opt/rh/devtoolset-10/enable ]; then
    export MANPATH="${MANPATH:-}"
    source /opt/rh/devtoolset-10/enable
fi

echo "========== COMPILER =========="
g++ --version
echo "========== BUILD IMAGE GLIBC =========="
ldd --version

# ----------------------------------------------------------
# 2. Install build tools
# manylinux2014 may not include wget in the image by default.
# ----------------------------------------------------------

if command -v yum >/dev/null 2>&1; then
    yum install -y wget curl unzip tar make pkgconfig zlib-devel binutils file
elif command -v dnf >/dev/null 2>&1; then
    dnf install -y wget curl unzip tar make pkgconf-pkg-config zlib-devel binutils file
else
    echo "Neither yum nor dnf is available; cannot install build tools." >&2
    exit 1
fi

command -v wget
command -v g++
command -v pkg-config
command -v readelf

# ----------------------------------------------------------
# 3. Install pinned CMake and Ninja
# ----------------------------------------------------------

export PATH="/opt/python/cp311-cp311/bin:$PATH"
python3.11 -m pip install --disable-pip-version-check cmake==3.27.9 ninja==1.11.1.1
cmake --version
ninja --version

# ----------------------------------------------------------
# 4. Clean and create build directories
# ----------------------------------------------------------

rm -rf "$WORK" "$DIST" "$OPENCV_PREFIX" "$ORT_PREFIX"
mkdir -p "$SOURCE_DIR" "$DIST"
cd "$WORK"

# ----------------------------------------------------------
# 5. Download BG Remover v0.8.0 source
# ----------------------------------------------------------

wget -O bg-remover.tar.gz \
    https://codeload.github.com/artisan-build/bg-remover/tar.gz/refs/tags/v0.8.0

tar -xzf bg-remover.tar.gz --strip-components=1 -C "$SOURCE_DIR"
test -f "$SOURCE_DIR/src/bg-remover.cpp"

# ----------------------------------------------------------
# 5A. Patch preprocessing and postprocessing for BiRefNet/U2NetP
# --no-sigmoid is used for U2NetP because its output is already a probability map.
# ----------------------------------------------------------

python3 - "$SOURCE_DIR/src/bg-remover.cpp" <<'PY_PATCH'
from pathlib import Path
import sys

source_path = Path(sys.argv[1])
source = source_path.read_text()

def replace_once(old, new, label):
    global source
    if old not in source:
        raise SystemExit(f"Could not find {label}; source version changed.")
    source = source.replace(old, new, 1)

replace_once(
    '    string modelPath = "";\n',
    '    string modelPath = "";\n    bool applySigmoid = true;\n',
    'ProcessingOptions modelPath field'
)

replace_once(
    'Mat runMLSegmentation(const Mat& image, const string& modelPath, const double mean[3], const double stdv[3], bool verbose) {',
    'Mat runMLSegmentation(const Mat& image, const string& modelPath, const double mean[3], const double stdv[3], bool verbose, bool applySigmoid) {',
    'runMLSegmentation function signature'
)

replace_once(
    '        rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);',
    '''        // Match rembg preprocessing: scale by the maximum pixel value in the resized image.
        double max_pixel_value = 255.0;
        minMaxLoc(rgb.reshape(1), nullptr, &max_pixel_value);
        if (max_pixel_value < 1.0) max_pixel_value = 1.0;
        rgb.convertTo(rgb, CV_32FC3, 1.0 / max_pixel_value);''',
    'RGB normalization line'
)

start_marker = '        // Min-max normalize the raw output to [0,1] before scaling.'
end_marker = '        // Convert to 8-bit (0-255)'
start = source.find(start_marker)
end = source.find(end_marker, start)
if start < 0 or end < 0:
    raise SystemExit('Could not find original ML mask normalization block; source version changed.')

replacement = r'''        // BiRefNet returns logits, so it requires sigmoid. U2NetP already
        // returns a probability/saliency map, so invoke with --no-sigmoid.
        Mat probability_mask;
        if (applySigmoid) {
            Mat negative_mask, exp_mask;
            multiply(mask, Scalar(-1.0), negative_mask);
            exp(negative_mask, exp_mask);
            Mat ones = Mat::ones(mask.size(), CV_32F);
            Mat denominator = ones + exp_mask;
            divide(ones, denominator, probability_mask);
        } else {
            mask.copyTo(probability_mask);
        }

        // Stretch the map to 0..1. Keep very low-confidence maps unchanged,
        // matching rembg's probability-stretch behavior.
        double mask_min = 0.0, mask_max = 0.0;
        minMaxLoc(probability_mask, &mask_min, &mask_max);
        Mat norm_mask;
        if (mask_min >= 0.0 && mask_max < 0.1) {
            probability_mask.copyTo(norm_mask);
        } else if (mask_max - mask_min > 1e-6) {
            probability_mask.convertTo(
                norm_mask,
                CV_32F,
                1.0 / (mask_max - mask_min),
                -mask_min / (mask_max - mask_min)
            );
        } else {
            probability_mask.copyTo(norm_mask);
        }

        // Resize the probability mask back to the original image dimensions.
        Mat result_mask;
        resize(norm_mask, result_mask, image.size(), 0, 0, INTER_LANCZOS4);

'''
source = source[:start] + replacement + source[end:]

replace_once(
    'mask2 = runMLSegmentation(image, opts.modelPath, opts.mean, opts.stdv, showVerbose);',
    'mask2 = runMLSegmentation(image, opts.modelPath, opts.mean, opts.stdv, showVerbose, opts.applySigmoid);',
    'runMLSegmentation call'
)

replace_once(
    '        } else if (arg == "--ml") {',
    '        } else if (arg == "--no-sigmoid") {\n            opts.applySigmoid = false;\n        } else if (arg == "--ml") {',
    'CLI --ml option'
)

# Optional help-text insertion. The CLI parser for --std is already present;
# source revisions may format or omit this exact help line, so do not fail
# the entire build merely because this documentation line differs.
help_std_line = '            cout << "  --std <r,g,b>           Input normalization std, RGB (default: 1.0,1.0,1.0)" << endl;\n'
help_no_sigmoid_line = '            cout << "  --no-sigmoid             Skip sigmoid for probability-output models such as U2NetP" << endl;\n'
if help_std_line in source:
    source = source.replace(help_std_line, help_std_line + help_no_sigmoid_line, 1)
else:
    print("NOTE: Exact --std help line not found; skipping optional help text insertion.")

source_path.write_text(source)
print('Patched U2NetP preprocessing and optional sigmoid post-processing.')
PY_PATCH

# ----------------------------------------------------------
# 6. Download and install ONNX Runtime 1.16.3
# Source code uses: <onnxruntime/onnxruntime_cxx_api.h>
# Therefore headers are placed under include/onnxruntime/.
# ----------------------------------------------------------

wget -O onnxruntime.tgz \
    "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz"

tar -xzf onnxruntime.tgz
ORT_SOURCE="$WORK/onnxruntime-linux-x64-${ORT_VERSION}"

mkdir -p "$ORT_PREFIX/include/onnxruntime" "$ORT_PREFIX/lib"
cp -a "$ORT_SOURCE/include/." "$ORT_PREFIX/include/onnxruntime/"
cp -a "$ORT_SOURCE/lib/." "$ORT_PREFIX/lib/"

test -f "$ORT_PREFIX/include/onnxruntime/onnxruntime_cxx_api.h"
test -f "$ORT_PREFIX/include/onnxruntime/onnxruntime_c_api.h"
test -f "$ORT_PREFIX/lib/${ORT_RUNTIME_NAME}"
test -e "$ORT_PREFIX/lib/libonnxruntime.so"

echo "ONNX Runtime headers and libraries installed."
ls -lh "$ORT_PREFIX/include/onnxruntime/onnxruntime_cxx_api.h"
ls -lh "$ORT_PREFIX/lib/${ORT_RUNTIME_NAME}"

# ----------------------------------------------------------
# 7. Download OpenCV 4.10.0
# ----------------------------------------------------------

wget -O opencv.zip \
    "https://github.com/opencv/opencv/archive/${OPENCV_VERSION}.zip"
unzip -q opencv.zip

# ----------------------------------------------------------
# 8. Configure OpenCV static build
# ----------------------------------------------------------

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

# ----------------------------------------------------------
# 9. Build and install OpenCV
# ----------------------------------------------------------

cmake --build "$OPENCV_BUILD" --parallel 2
cmake --install "$OPENCV_BUILD"

OPENCV_INCLUDE="$OPENCV_PREFIX/include/opencv4"
OPENCV_LIB="$OPENCV_PREFIX/lib"

test -f "$OPENCV_INCLUDE/opencv2/opencv.hpp"
test -f "$OPENCV_LIB/libopencv_core.a"
test -f "$OPENCV_LIB/libopencv_imgproc.a"
test -f "$OPENCV_LIB/libopencv_imgcodecs.a"

# ----------------------------------------------------------
# 10. Locate OpenCV pkg-config metadata
# ----------------------------------------------------------

PC_FILE="$(find "$OPENCV_PREFIX" -name opencv4.pc -print -quit)"
if [ -z "$PC_FILE" ]; then
    echo "OpenCV opencv4.pc was not generated." >&2
    find "$OPENCV_PREFIX" -name '*.pc' -print || true
    exit 1
fi

export PKG_CONFIG_PATH="$(dirname "$PC_FILE")"
pkg-config --modversion opencv4
OPENCV_CFLAGS="$(pkg-config --cflags opencv4)"
OPENCV_LIBS="$(pkg-config --libs --static opencv4)"

# ----------------------------------------------------------
# 11. Copy ONNX Runtime using its exact SONAME filename
# ----------------------------------------------------------

cp -L "$ORT_PREFIX/lib/${ORT_RUNTIME_NAME}" "$ORT_RUNTIME"
# Also provide the conventional .so.1 filename for convenience/older checks.
# The executable itself still loads the exact SONAME file above.
cp -L "$ORT_PREFIX/lib/${ORT_RUNTIME_NAME}" "$DIST/libonnxruntime.so.1"
test -f "$ORT_RUNTIME"
test -f "$DIST/libonnxruntime.so.1"

echo "Runtime library copied to: $ORT_RUNTIME"
ls -lh "$ORT_RUNTIME" "$DIST/libonnxruntime.so.1"

# ----------------------------------------------------------
# 12. Compile BG Remover
# ----------------------------------------------------------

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

# ----------------------------------------------------------
# 13. Inspect artifacts and required symbol versions
# ----------------------------------------------------------

BINARY="$DIST/bg-remover-centos7-x86_64"

echo "========== OUTPUT FILES =========="
ls -lh "$DIST"
file "$BINARY" "$ORT_RUNTIME" "$DIST/libonnxruntime.so.1"

echo "========== BINARY GLIBC SYMBOLS =========="
readelf --version-info "$BINARY" | grep -o 'GLIBC_[0-9.]*' | sort -Vu || true

echo "========== ONNX RUNTIME GLIBC SYMBOLS =========="
readelf --version-info "$ORT_RUNTIME" | grep -o 'GLIBC_[0-9.]*' | sort -Vu || true

echo "========== ONNX RUNTIME GLIBCXX SYMBOLS =========="
readelf --version-info "$ORT_RUNTIME" | grep -o 'GLIBCXX_[0-9.]*' | sort -Vu || true

echo "========== ONNX RUNTIME CXXABI SYMBOLS =========="
readelf --version-info "$ORT_RUNTIME" | grep -o 'CXXABI_[0-9.]*' | sort -Vu || true

# The target cPanel server reported GLIBC 2.17 and GLIBCXX_3.4.19.
MAX_GLIBC="$(readelf --version-info "$BINARY" "$ORT_RUNTIME" | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -n 1 || true)"
if [ -n "$MAX_GLIBC" ]; then
    GLIBC_LIMIT_CHECK="$(printf '%s\n' "$MAX_GLIBC" GLIBC_2.17 | sort -V | tail -n 1)"
    if [ "$GLIBC_LIMIT_CHECK" = "$MAX_GLIBC" ] && [ "$MAX_GLIBC" != "GLIBC_2.17" ]; then
        echo "GLIBC requirement exceeds 2.17: $MAX_GLIBC" >&2
        exit 1
    fi
fi

MAX_GLIBCXX="$(readelf --version-info "$BINARY" "$ORT_RUNTIME" | grep -o 'GLIBCXX_[0-9.]*' | sort -Vu | tail -n 1 || true)"
if [ -n "$MAX_GLIBCXX" ]; then
    GLIBCXX_LIMIT_CHECK="$(printf '%s\n' "$MAX_GLIBCXX" GLIBCXX_3.4.19 | sort -V | tail -n 1)"
    if [ "$GLIBCXX_LIMIT_CHECK" = "$MAX_GLIBCXX" ] && [ "$MAX_GLIBCXX" != "GLIBCXX_3.4.19" ]; then
        echo "GLIBCXX requirement exceeds server support (3.4.19): $MAX_GLIBCXX" >&2
        exit 1
    fi
fi

# ----------------------------------------------------------
# 14. Check shared-library resolution
# ----------------------------------------------------------

echo "========== EXECUTABLE LDD =========="
ldd "$BINARY"
echo "========== ONNX RUNTIME LDD =========="
ldd "$ORT_RUNTIME"

if ldd "$BINARY" | grep -q 'not found'; then
    echo "Executable has unresolved shared-library dependencies." >&2
    exit 1
fi

if ldd "$ORT_RUNTIME" | grep -q 'not found'; then
    echo "ONNX Runtime has unresolved shared-library dependencies." >&2
    exit 1
fi

# Confirm executable has the expected ONNX Runtime SONAME dependency.
if ! readelf -d "$BINARY" | grep -Fq "$ORT_RUNTIME_NAME"; then
    echo "Executable does not list the expected ONNX Runtime SONAME: $ORT_RUNTIME_NAME" >&2
    readelf -d "$BINARY"
    exit 1
fi

# ----------------------------------------------------------
# 15. Test CLI startup with co-located ONNX Runtime
# ----------------------------------------------------------

LD_LIBRARY_PATH="$DIST${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$BINARY" --help

echo "========== BUILD AND BASIC CLI TEST COMPLETED =========="
echo "Artifacts are in: $DIST"

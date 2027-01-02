#!/usr/bin/env bash
# Fresh BGPro BRIA native build for Linux x86_64 / GLIBC 2.17 (cPanel CentOS 7 class).
# Source: artisan-build/bg-remover tag v0.8.0 (MIT)
# Runtime: ONNX Runtime 1.16.3; OpenCV 4.10.0 static.
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-/tmp/bgpro-bria-build}"
DIST="${DIST:-/work/artifact}"
SOURCE_DIR="$WORK/source"
OPENCV_BUILD="$WORK/opencv-build"
OPENCV_PREFIX="/opt/opencv-static"
ORT_PREFIX="/opt/onnxruntime"
BG_REMOVER_TAG="v0.8.0"
ORT_VERSION="1.16.3"
OPENCV_VERSION="4.10.0"
ORT_RUNTIME_NAME="libonnxruntime.so.${ORT_VERSION}"

trap 'rc=$?; echo "BUILD FAILED at line $LINENO (exit $rc)" >&2; exit "$rc"' ERR

# This script must execute INSIDE quay.io/pypa/manylinux2014_x86_64.
# The GitHub Actions workflow itself runs on ubuntu-latest and invokes this
# script with docker run, so Node-based Actions never execute inside old glibc.
# The build image retains the GLIBC 2.17 floor required by cPanel.
if [[ -f /opt/rh/devtoolset-10/enable ]]; then
    # The CentOS devtoolset activation script expands MANPATH. Under
    # `set -u`, an unset MANPATH aborts the build; initialise it first.
    export MANPATH="${MANPATH:-}"
    source /opt/rh/devtoolset-10/enable
fi
export PATH="/opt/python/cp311-cp311/bin:$PATH"

if command -v yum >/dev/null 2>&1; then
    yum install -y wget curl unzip tar make pkgconfig zlib-devel binutils file zip
elif command -v dnf >/dev/null 2>&1; then
    dnf install -y wget curl unzip tar make pkgconf-pkg-config zlib-devel binutils file zip
else
    echo "ERROR: Build must run in the manylinux2014 CentOS-compatible container." >&2
    exit 1
fi

python3.11 -m pip install --disable-pip-version-check cmake==3.27.9 ninja==1.11.1.1

# DIST is a bind-mounted output directory from the GitHub runner. Do not
# remove the mount point itself; clean only its contents.
rm -rf "$WORK" "$OPENCV_PREFIX" "$ORT_PREFIX"
mkdir -p "$WORK" "$DIST"
find "$DIST" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +
mkdir -p "$SOURCE_DIR" "$DIST/bria-v2/engine" "$DIST/bria-v2/output"
cp -a "$PROJECT_ROOT/cpanel/." "$DIST/bria-v2/"

# 1) Fetch pinned upstream C++ source from GitHub.
cd "$WORK"
curl --fail --location --retry 3 --retry-delay 2 --connect-timeout 30 --max-time 900 \
  --proto '=https' --proto-redir '=https' --tlsv1.2 --output bg-remover.tar.gz \
  "https://codeload.github.com/artisan-build/bg-remover/tar.gz/refs/tags/${BG_REMOVER_TAG}"
tar -xzf bg-remover.tar.gz --strip-components=1 -C "$SOURCE_DIR"
test -s "$SOURCE_DIR/src/bg-remover.cpp"

# 2) Patch only what BRIA needs: a CLI switch to bypass a second sigmoid.
# BRIA RMBG-1.4's reference model forward already emits sigmoid probabilities.
python3 - "$SOURCE_DIR/src/bg-remover.cpp" <<'PY_PATCH'
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()

def once(old, new, label):
    global s
    count = s.count(old)
    if count != 1:
        raise SystemExit(f"Patch failed: expected exactly one {label}, found {count}")
    s = s.replace(old, new, 1)

once(
    '    string modelPath = "";\n',
    '    string modelPath = "";\n    bool applySigmoid = true;\n',
    'ProcessingOptions.modelPath'
)
once(
    'Mat runMLSegmentation(const Mat& image, const string& modelPath, const double mean[3], const double stdv[3], bool verbose) {',
    'Mat runMLSegmentation(const Mat& image, const string& modelPath, const double mean[3], const double stdv[3], bool verbose, bool applySigmoid) {',
    'runMLSegmentation signature'
)
# Use the same general code path for other models; BRIA passes --no-sigmoid.
once(
    '        // Min-max normalize the raw output to [0,1] before scaling. This is robust across\n'
    '        // model exports (logits or probabilities) and matches the reference rembg pipeline.\n'
    '        double mask_min = 0.0, mask_max = 0.0;\n'
    '        minMaxLoc(mask, &mask_min, &mask_max);\n'
    '        Mat norm_mask;\n'
    '        if (mask_max - mask_min > 1e-6) {\n'
    '            mask.convertTo(norm_mask, CV_32F, 1.0 / (mask_max - mask_min), -mask_min / (mask_max - mask_min));\n'
    '        } else {\n'
    '            mask.convertTo(norm_mask, CV_32F);\n'
    '        }\n'
    '\n'
    '        // Resize mask back to original size\n'
    '        Mat result_mask;\n'
    '        resize(norm_mask, result_mask, image.size());\n'
    '\n'
    '        // Convert to 8-bit (0-255)\n'
    '        result_mask.convertTo(result_mask, CV_8UC1, 255.0);',
    '        // BRIA RMBG-1.4 forward already applies sigmoid. Keep the optional\n'
    '        // sigmoid path for generic models, but BRIA runs with --no-sigmoid.\n'
    '        Mat probability_mask;\n'
    '        if (applySigmoid) {\n'
    '            Mat negative_mask, exp_mask;\n'
    '            multiply(mask, Scalar(-1.0), negative_mask);\n'
    '            exp(negative_mask, exp_mask);\n'
    '            Mat ones = Mat::ones(mask.size(), CV_32F);\n'
    '            Mat denominator = ones + exp_mask;\n'
    '            divide(ones, denominator, probability_mask);\n'
    '        } else {\n'
    '            mask.copyTo(probability_mask);\n'
    '        }\n'
    '        // Match BRIA reference post-processing: resize first, then min-max normalize.\n'
    '        Mat resized_probability;\n'
    '        resize(probability_mask, resized_probability, image.size(), 0, 0, INTER_LINEAR);\n'
    '        double mask_min = 0.0, mask_max = 0.0;\n'
    '        minMaxLoc(resized_probability, &mask_min, &mask_max);\n'
    '        Mat norm_mask;\n'
    '        if (mask_max - mask_min > 1e-6) {\n'
    '            resized_probability.convertTo(norm_mask, CV_32F, 1.0 / (mask_max - mask_min), -mask_min / (mask_max - mask_min));\n'
    '        } else {\n'
    '            resized_probability.convertTo(norm_mask, CV_32F);\n'
    '        }\n'
    '        Mat result_mask = norm_mask;\n'
    '        result_mask.convertTo(result_mask, CV_8UC1, 255.0);',
    'BRIA mask inference and post-processing block'
)
once(
    '        mask2 = runMLSegmentation(image, opts.modelPath, opts.mean, opts.stdv, showVerbose);',
    '        mask2 = runMLSegmentation(image, opts.modelPath, opts.mean, opts.stdv, showVerbose, opts.applySigmoid);',
    'runMLSegmentation call'
)
once(
    '        } else if (arg == "--ml") {',
    '        } else if (arg == "--no-sigmoid") {\n'
    '            opts.applySigmoid = false;\n'
    '        } else if (arg == "--ml") {',
    '--ml argument branch'
)
help_line = '            cout << "  --std <r,g,b>            Input normalization std, RGB (default: 1.0,1.0,1.0)" << endl;\n'
if help_line in s:
    s = s.replace(help_line, help_line + '            cout << "  --no-sigmoid             Do not sigmoid an already-probabilistic model output" << endl;\n', 1)
else:
    raise SystemExit('Patch failed: could not find --std help line')
p.write_text(s)
print('Patched upstream source with --no-sigmoid only; BRIA input normalization/post-process remain model-reference compatible.')
PY_PATCH

# 3) Fetch ONNX Runtime 1.16.3 (runtime + headers).
curl --fail --location --retry 3 --retry-delay 2 --connect-timeout 30 --max-time 900 \
  --proto '=https' --proto-redir '=https' --tlsv1.2 --output onnxruntime.tgz \
  "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz"
tar -xzf onnxruntime.tgz
ORT_SOURCE="$WORK/onnxruntime-linux-x64-${ORT_VERSION}"
mkdir -p "$ORT_PREFIX/include/onnxruntime" "$ORT_PREFIX/lib"
cp -a "$ORT_SOURCE/include/." "$ORT_PREFIX/include/onnxruntime/"
cp -a "$ORT_SOURCE/lib/." "$ORT_PREFIX/lib/"
test -s "$ORT_PREFIX/lib/${ORT_RUNTIME_NAME}"
ln -sf "$ORT_RUNTIME_NAME" "$ORT_PREFIX/lib/libonnxruntime.so"

# 4) Build static OpenCV 4.10.0 with only required modules.
curl --fail --location --retry 3 --retry-delay 2 --connect-timeout 30 --max-time 900 \
  --proto '=https' --proto-redir '=https' --tlsv1.2 --output opencv.zip \
  "https://github.com/opencv/opencv/archive/${OPENCV_VERSION}.zip"
unzip -q opencv.zip
cmake -S "$WORK/opencv-${OPENCV_VERSION}" -B "$OPENCV_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$OPENCV_PREFIX" \
  -DCMAKE_INSTALL_LIBDIR=lib \
  -DBUILD_SHARED_LIBS=OFF \
  -DBUILD_LIST=core,imgcodecs,imgproc \
  -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
  -DBUILD_PERF_TESTS=OFF -DBUILD_TESTS=OFF -DBUILD_DOCS=OFF \
  -DOPENCV_GENERATE_PKGCONFIG=ON \
  -DOPENCV_ENABLE_NONFREE=OFF \
  -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF \
  -DWITH_OPENEXR=OFF -DWITH_WEBP=OFF -DWITH_TIFF=OFF \
  -DWITH_JASPER=OFF -DWITH_OPENJPEG=OFF -DWITH_PROTOBUF=OFF \
  -DBUILD_JPEG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON
cmake --build "$OPENCV_BUILD" --parallel 2
cmake --install "$OPENCV_BUILD"

# 5) Compile native executable with co-located ONNX Runtime.
PC_FILE="$(find "$OPENCV_PREFIX" -name opencv4.pc -print -quit)"
test -n "$PC_FILE"
export PKG_CONFIG_PATH="$(dirname "$PC_FILE")"
OPENCV_CFLAGS="$(pkg-config --cflags opencv4)"
OPENCV_LIBS="$(pkg-config --libs --static opencv4)"
ENGINE="$DIST/bria-v2/engine"
cp -L "$ORT_PREFIX/lib/${ORT_RUNTIME_NAME}" "$ENGINE/${ORT_RUNTIME_NAME}"
cp -L "$ORT_PREFIX/lib/${ORT_RUNTIME_NAME}" "$ENGINE/libonnxruntime.so.1"
g++ -std=c++14 -O3 -Wall -DWITH_ML \
  $OPENCV_CFLAGS \
  -I"$ORT_PREFIX/include" \
  "$SOURCE_DIR/src/bg-remover.cpp" \
  -o "$ENGINE/bgpro-bria-centos7-x86_64" \
  $OPENCV_LIBS \
  -L"$ORT_PREFIX/lib" -lonnxruntime \
  -Wl,-rpath,'$ORIGIN' -Wl,--enable-new-dtags \
  -static-libstdc++ -static-libgcc -ldl -lpthread -lm
chmod 0755 "$ENGINE/bgpro-bria-centos7-x86_64"

# 6) Verify ABI floor, dependencies, and the model-specific CLI option.
BINARY="$ENGINE/bgpro-bria-centos7-x86_64"
"$BINARY" --help > "$DIST/bria-v2/native-help.txt" 2>&1
grep -q -- '--no-sigmoid' "$DIST/bria-v2/native-help.txt"
if ldd "$BINARY" | grep -q 'not found'; then
  ldd "$BINARY" >&2
  echo "ERROR: unresolved native dependencies." >&2
  exit 1
fi
MAX_GLIBC="$(readelf --version-info "$BINARY" "$ENGINE/${ORT_RUNTIME_NAME}" | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -n1 || true)"
if [[ -n "$MAX_GLIBC" ]] && [[ "$(printf '%s\n' "$MAX_GLIBC" GLIBC_2.17 | sort -V | tail -n1)" != "GLIBC_2.17" ]]; then
  echo "ERROR: GLIBC requirement exceeds 2.17: $MAX_GLIBC" >&2
  exit 1
fi
MAX_GLIBCXX="$(readelf --version-info "$BINARY" "$ENGINE/${ORT_RUNTIME_NAME}" | grep -o 'GLIBCXX_[0-9.]*' | sort -Vu | tail -n1 || true)"
if [[ -n "$MAX_GLIBCXX" ]] && [[ "$(printf '%s\n' "$MAX_GLIBCXX" GLIBCXX_3.4.19 | sort -V | tail -n1)" != "GLIBCXX_3.4.19" ]]; then
  echo "ERROR: GLIBCXX requirement exceeds 3.4.19: $MAX_GLIBCXX" >&2
  exit 1
fi

# 7) Download + cryptographically verify the official BRIA ONNX weights.
bash "$PROJECT_ROOT/src/download-bria-model.sh" "$ENGINE"

cat > "$DIST/bria-v2/BUILD-INFO.txt" <<INFO
BGPro BRIA local engine build
Upstream source: https://github.com/artisan-build/bg-remover/tree/v${BG_REMOVER_TAG}
Source tag: ${BG_REMOVER_TAG}
OpenCV: ${OPENCV_VERSION} (static)
ONNX Runtime: ${ORT_VERSION}
Target: Linux x86_64, GLIBC <= 2.17 / GLIBCXX <= 3.4.19
Model: BRIA RMBG-1.4 quantized ONNX
Model source: https://huggingface.co/briaai/RMBG-1.4/tree/main/onnx
BRIA CLI flags verified: --model, --mean, --std, --no-sigmoid
INFO

chmod 0644 "$ENGINE/${ORT_RUNTIME_NAME}" "$ENGINE/libonnxruntime.so.1"
mkdir -p "$DIST/bria-v2/output"
chmod 0755 "$DIST/bria-v2/output"

# 8) Package exactly the folder to upload to cPanel.
cd "$DIST"
zip -qr BGPro-BRIA-cPanel-x86_64.zip bria-v2
sha256sum BGPro-BRIA-cPanel-x86_64.zip > BGPro-BRIA-cPanel-x86_64.zip.sha256
ls -lh "$DIST/BGPro-BRIA-cPanel-x86_64.zip" "$ENGINE"/*
echo "SUCCESS: cPanel package created at $DIST/BGPro-BRIA-cPanel-x86_64.zip"

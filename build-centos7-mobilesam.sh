#!/bin/bash
# Build the native Linux MobileSAM CLI after build-centos7.sh has created
# /opt/opencv-static, /opt/onnxruntime and /work/artifact.
set -Eeuo pipefail
set -x

if [ -f /opt/rh/devtoolset-10/enable ]; then
  export MANPATH="${MANPATH:-}"
  source /opt/rh/devtoolset-10/enable
fi

ROOT="/work"
DIST="$ROOT/artifact"
ORT_PREFIX="/opt/onnxruntime"
OPENCV_PREFIX="/opt/opencv-static"
ORT_VERSION="1.16.3"
ORT_RUNTIME_NAME="libonnxruntime.so.${ORT_VERSION}"

test -d "$DIST" || { echo "Run build-centos7.sh first." >&2; exit 1; }
test -f "$ORT_PREFIX/include/onnxruntime/onnxruntime_cxx_api.h"
test -f "$ORT_PREFIX/lib/$ORT_RUNTIME_NAME"
test -f "$OPENCV_PREFIX/include/opencv4/opencv2/opencv.hpp"
test -f "$ROOT/src/bgpro-mobilesam.cpp"

PC_FILE="$(find "$OPENCV_PREFIX" -name opencv4.pc -print -quit)"
test -n "$PC_FILE"
export PKG_CONFIG_PATH="$(dirname "$PC_FILE")"

OPENCV_CFLAGS="$(pkg-config --cflags opencv4)"
OPENCV_LIBS="$(pkg-config --libs --static opencv4)"

wget -q -O "$DIST/mobile-sam-encoder.onnx" \
  "https://huggingface.co/comet3d/mobile-sam-onnx/resolve/main/mobile-sam-encoder.onnx"
wget -q -O "$DIST/mobile-sam-decoder.onnx" \
  "https://huggingface.co/comet3d/mobile-sam-onnx/resolve/main/mobile-sam-decoder.onnx"

echo "bee5fb7c94907c8c43677502d4511cd64c58bd9d18038e1735e45f2cf17f4792  $DIST/mobile-sam-encoder.onnx" | sha256sum -c -
echo "20b226be3b52997e60f321bc6f84f415aefa4ef2904dbf0d5e41973db154a6b9  $DIST/mobile-sam-decoder.onnx" | sha256sum -c -

g++ -std=c++17 -O2 -Wall -Wextra \
  $OPENCV_CFLAGS \
  -I"$ORT_PREFIX/include" \
  "$ROOT/src/bgpro-mobilesam.cpp" \
  -o "$DIST/bgpro-mobilesam-centos7-x86_64" \
  $OPENCV_LIBS \
  -L"$ORT_PREFIX/lib" -lonnxruntime \
  -Wl,-rpath,'$ORIGIN' \
  -static-libstdc++ -static-libgcc \
  -ldl -lpthread -lm

chmod 755 "$DIST/bgpro-mobilesam-centos7-x86_64"
cp -L "$ORT_PREFIX/lib/$ORT_RUNTIME_NAME" "$DIST/$ORT_RUNTIME_NAME"
cp -L "$ORT_PREFIX/lib/$ORT_RUNTIME_NAME" "$DIST/libonnxruntime.so.1"

export LD_LIBRARY_PATH="$DIST${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$DIST/bgpro-mobilesam-centos7-x86_64" --help

if ldd "$DIST/bgpro-mobilesam-centos7-x86_64" | grep -q 'not found'; then
  echo "Unresolved shared libraries in MobileSAM binary." >&2
  exit 1
fi

echo "========== MOBILE SAM ARTIFACTS =========="
ls -lh "$DIST/bgpro-mobilesam-centos7-x86_64" \
  "$DIST/mobile-sam-encoder.onnx" "$DIST/mobile-sam-decoder.onnx" \
  "$DIST/$ORT_RUNTIME_NAME"


echo "========== MOBILE SAM GLIBC SYMBOLS =========="
readelf --version-info "$DIST/bgpro-mobilesam-centos7-x86_64" | grep -o 'GLIBC_[0-9.]*' | sort -Vu || true
MAX_GLIBC="$(readelf --version-info "$DIST/bgpro-mobilesam-centos7-x86_64" | grep -o 'GLIBC_[0-9.]*' | sort -Vu | tail -n 1 || true)"
if [ -n "$MAX_GLIBC" ]; then
  GLIBC_CHECK="$(printf '%s\n' "$MAX_GLIBC" GLIBC_2.17 | sort -V | tail -n 1)"
  if [ "$GLIBC_CHECK" = "$MAX_GLIBC" ] && [ "$MAX_GLIBC" != "GLIBC_2.17" ]; then
    echo "MobileSAM binary requires $MAX_GLIBC; cPanel supports GLIBC 2.17." >&2
    exit 1
  fi
fi

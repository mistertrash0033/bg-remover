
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

# Create the correct header directory structure
mkdir -p "$ORT_PREFIX/include/onnxruntime"
mkdir -p "$ORT_PREFIX/lib"

# Copy ONNX Runtime headers
cp -r "$ORT_SOURCE/include/"* "$ORT_PREFIX/include/onnxruntime/"

# Copy ONNX Runtime libraries
cp -r "$ORT_SOURCE/lib/"* "$ORT_PREFIX/lib/"

# Verify required files
test -f "$ORT_PREFIX/include/onnxruntime/onnxruntime_cxx_api.h"
test -f "$ORT_PREFIX/include/onnxruntime/onnxruntime_c_api.h"
test -f "$ORT_PREFIX/lib/libonnxruntime.so.${ORT_VERSION}"

echo "ONNX Runtime headers and libraries installed successfully."

ls -lh "$ORT_PREFIX/include/onnxruntime/onnxruntime_cxx_api.h"
ls -lh "$ORT_PREFIX/lib/libonnxruntime.so.${ORT_VERSION}"

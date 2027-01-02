#!/usr/bin/env bash
set -Eeuo pipefail

MODEL_DIR="${1:-engine}"
MODEL_NAME="bria-rmbg-1.4-quantized.onnx"
MODEL_PATH="$MODEL_DIR/$MODEL_NAME"
MODEL_URL="https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx"
EXPECTED_SIZE="44403226"
EXPECTED_SHA256="a6648479275dfd0ede0f3a8abc20aa5c437b394681b05e5af6d268250aaf40f3"

mkdir -p "$MODEL_DIR"
rm -f "$MODEL_PATH.part"

echo "Downloading official BRIA RMBG-1.4 quantized ONNX model..."
if command -v curl >/dev/null 2>&1; then
    curl --fail --location --retry 3 --retry-delay 2 --output "$MODEL_PATH.part" "$MODEL_URL"
elif command -v wget >/dev/null 2>&1; then
    wget --tries=3 --output-document="$MODEL_PATH.part" "$MODEL_URL"
else
    echo "ERROR: curl or wget is required." >&2
    exit 1
fi

ACTUAL_SIZE="$(wc -c < "$MODEL_PATH.part" | tr -d ' ')"
if [[ "$ACTUAL_SIZE" != "$EXPECTED_SIZE" ]]; then
    echo "ERROR: Model size mismatch. Expected $EXPECTED_SIZE bytes; got $ACTUAL_SIZE." >&2
    rm -f "$MODEL_PATH.part"
    exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL_SHA="$(sha256sum "$MODEL_PATH.part" | awk '{print $1}')"
else
    ACTUAL_SHA="$(shasum -a 256 "$MODEL_PATH.part" | awk '{print $1}')"
fi
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA256" ]]; then
    echo "ERROR: SHA-256 mismatch. The downloaded model is not the pinned official file." >&2
    rm -f "$MODEL_PATH.part"
    exit 1
fi

mv "$MODEL_PATH.part" "$MODEL_PATH"
chmod 0644 "$MODEL_PATH"
echo "Verified model: $MODEL_PATH"
ls -lh "$MODEL_PATH"
echo "SHA256: $ACTUAL_SHA"

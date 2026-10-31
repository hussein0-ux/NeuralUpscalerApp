#!/bin/bash
set -euo pipefail
QAIRT_URL='https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.50.0.260828/v2.50.0.260828.zip'
HTP=75   # Hexagon v75 = Snapdragon 8 Gen 3
OUT="$(cd "$(dirname "$0")/.." && pwd)/app/src/main/jniLibs/arm64-v8a"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
wget -q "$QAIRT_URL" -O "$tmp/sdk.zip"
unzip -q "$tmp/sdk.zip" '*.so' -d "$tmp"
mkdir -p "$OUT"
copy() {
  local f
  f=$(find "$tmp" -name "$1" -path "$2" | head -n1)
  if [ -z "$f" ]; then echo "MISSING $1"; return 1; fi
  cp "$f" "$OUT/"; echo "copied $f"
}
copy libQnnSystem.so '*aarch64-android*'
copy libQnnHtp.so '*aarch64-android*'
copy "libQnnHtpV${HTP}Stub.so" '*aarch64-android*'
copy "libQnnHtpV${HTP}Skel.so" "*hexagon-v${HTP}*"
copy libQnnHtpPrepare.so '*aarch64-android*' || echo "(optional) HtpPrepare not in this SDK"
ls -la "$OUT"

#!/bin/bash
# Downloads Qualcomm AI Runtime (QAIRT) and copies the Hexagon libs LiteRT needs into jniLibs.
# Run before building (CI does this). Using QAIRT means you accept Qualcomm's license terms:
# https://softwarecenter.qualcomm.com  Do not commit the resulting .so files.
set -e
QAIRT_URL='https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.50.0.260828/v2.50.0.260828.zip'
QAIRT_DIR='qairt/2.50.0.260828'
HTP=75   # Hexagon v75 = Snapdragon 8 Gen 3 (S24 Ultra). 8 Elite = 79.
OUT="$(cd "$(dirname "$0")/.." && pwd)/app/src/main/jniLibs/arm64-v8a"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
wget -q "$QAIRT_URL" -O "$tmp/sdk.zip"
unzip -q "$tmp/sdk.zip" '*.so' -d "$tmp"
mkdir -p "$OUT"
for f in \
  lib/aarch64-android/libQnnSystem.so \
  lib/aarch64-android/libQnnHtp.so \
  lib/aarch64-android/libQnnHtpPrepare.so \
  lib/aarch64-android/libQnnHtpV${HTP}Stub.so \
  lib/hexagon-v${HTP}/unsigned/libQnnHtpV${HTP}Skel.so; do
  if [ -f "$tmp/$QAIRT_DIR/$f" ]; then cp "$tmp/$QAIRT_DIR/$f" "$OUT/"; echo "copied $f"; else echo "MISSING $f"; fi
done

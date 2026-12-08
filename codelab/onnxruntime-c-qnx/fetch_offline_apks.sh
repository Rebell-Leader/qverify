#!/bin/sh
# Download and verify the apk files for an offline `apk add` of onnxruntime 1.24.4.
#   sh fetch_offline_apks.sh offline-apks-x86_64.txt apks
# Each line of the list is "<url> <sha256>". The list matches the x86_64 QNX 8.0 Quick Start
# image used in the codelab; packages that image already has are not in it.
set -eu
list=$1
dir=${2:-apks}
mkdir -p "$dir"
while read -r url sum; do
    [ -n "$url" ] || continue
    f="$dir/${url##*/}"
    [ -f "$f" ] || curl -fsSL -o "$f" "$url"
    echo "$sum  $f" | sha256sum -c --quiet - || { echo "checksum mismatch: $f" >&2; exit 1; }
done < "$list"
echo "$(ls "$dir"/*.apk | wc -l) apk files verified in $dir/"

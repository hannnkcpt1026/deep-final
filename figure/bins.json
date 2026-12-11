#!/usr/bin/env bash
# Download freMTPL2freq and freMTPL2sev from CASdatasets version 1.2-1 (pinned commit).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
DEST="$ROOT/data/CASdatasets"
COMMIT=227fb56b8734bdb7c0327a41180e01d2ddaeaf26   # CASdatasets 1.2-1
if [ ! -d "$DEST/.git" ]; then
  git clone --filter=blob:none --no-checkout https://github.com/dutangc/CASdatasets "$DEST"
fi
cd "$DEST"
git sparse-checkout set --no-cone /DESCRIPTION /data/freMTPL2freq.rda /data/freMTPL2sev.rda
git checkout -q "$COMMIT"
grep '^Version' DESCRIPTION
ls -l data

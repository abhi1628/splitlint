#!/bin/bash
# fetch_repo.sh URL DEST : shallow, blobless, sparse clone keeping only .py/.ipynb under 5 MB
url=$1; dest=$2; tmp=$(mktemp -d)
export GIT_TERMINAL_PROMPT=0
timeout 120 git clone -q --depth 1 --filter=blob:limit=5m --no-checkout "$url" "$tmp/r" 2>/dev/null || { rm -rf "$tmp"; echo "FAIL $url"; exit 1; }
cd "$tmp/r" && git sparse-checkout set --no-cone '*.py' '*.ipynb' 2>/dev/null && timeout 120 git checkout -q 2>/dev/null
mkdir -p "$dest"; find . -path ./.git -prune -o -type f \( -name "*.py" -o -name "*.ipynb" \) -size -5M -print | while read -r f; do mkdir -p "$dest/$(dirname "$f")"; cp "$f" "$dest/$f"; done
echo "$(git rev-parse HEAD 2>/dev/null)" > "$dest/.commit"
rm -rf "$tmp"

#!/usr/bin/env bash
# Download a dataset file by file (for datasets whose bundled zip download fails). usage: fetch_dataset_files.sh owner/slug
set -u
K=/home/rajm012/miniconda3/bin/kaggle; DS=$1; D=data/external/${DS/\//__}; mkdir -p "$D"
tok=""; files=()
while :; do
  out=$($K datasets files "$DS" --page-size 200 ${tok:+--page-token "$tok"} 2>&1)
  while read -r name size _; do [[ "$size" =~ ^[0-9]+$ ]] && files+=("$name"); done <<< "$(echo "$out" | tail -n +2)"
  tok=$(echo "$out" | sed -n 's/^Next Page Token = //p'); [ -z "$tok" ] && break
done
echo "${#files[@]} files"
for f in "${files[@]}"; do
  [ -e "$D/$f" ] && continue
  mkdir -p "$D/$(dirname "$f")"
  $K datasets download "$DS" -f "$f" -p "$D/$(dirname "$f")" -q >/dev/null 2>&1 || echo "FAILED $f"
  z="$D/$(dirname "$f")/$(basename "$f").zip"; [ -f "$z" ] && unzip -oq "$z" -d "$D/$(dirname "$f")" && rm -f "$z"
done
du -sh "$D"

#!/bin/bash
# compare/all.sh FROST_CHECKOUT [amd]: both kernels against the originals, byte for byte
set -e
cd "$(dirname "$0")/.."
frost=$1 cards="nvidia ${2:+amd}" out=target/compare
mkdir -p "$out"
while read -r form rows groups padding seed; do
  in="$out/$form-$rows.in"
  python3 compare/make_input.py $form $rows $groups $padding $seed "$in"
  "${CARGO_TARGET_DIR:-target}/release/proved-kernels" $form "$in" "$in.proved"
  for card in $cards; do
    python3 compare/original.py "$frost" $card $form "$in" "$in.$card"
    cmp "$in.proved" "$in.$card" && echo "same bytes"
  done
done <<CASES
q8_0 2048 64 0 1
q8_0 1021 61 30 2
q4_k 2048 8 0 3
q4_k 1021 7 30 4
CASES

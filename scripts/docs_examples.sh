#!/usr/bin/env bash
# Build and run the Fortran documentation examples, regenerating snippets and stdout captures:
#
#   docs/examples/src/*.F90      hand-written standalone Fortran programs with marker comments:
#                                  !run [-s] ID COMMAND             command capture (-s appends [exit status N])
#                                  !region NAME ... !endregion NAME dedented region snippet
#   docs/examples/snippets/      generated: <prog>.F90 (markers stripped) and <prog>-<region>.F90 (dedented)
#   docs/examples/output/        generated: <ID>.txt ("$ COMMAND" + deterministic stdout)
#   docs/examples/device/        captured on GPU hardware (RTX 4070 nvfortran OpenACC), never overwritten here
#
# Usage:
#   bash scripts/docs_examples.sh           regenerate docs/examples/{snippets,output}/
#   bash scripts/docs_examples.sh --check   verify 0 byte drift without modifying docs/examples/
set -euo pipefail

check_only=0
if [[ "${1:-}" == "--check" ]]; then
  check_only=1
  shift
fi
[[ $# -eq 0 ]] || { echo "usage: $0 [--check]" >&2; exit 2; }

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ex=$root/docs/examples
build=$root/build/docs-examples
lib=$root/lib/gnu/static
run_dir=$build/run
home=/home/user
fc=${FC:-gfortran}

[[ -d "$root/src/third_party/PENF/src" ]] || (cd "$root" && fobis fetch)
(cd "$root" && fobis build --mode static-gnu) > "$root/build-docs-examples.log" 2>&1 || {
  cat "$root/build-docs-examples.log" >&2
  rm -f "$root/build-docs-examples.log"
  echo "docs_examples: static-gnu library build failed" >&2
  exit 1
}
rm -f "$root/build-docs-examples.log"

rm -rf -- "$build"
if [[ $check_only -eq 1 ]]; then
  out_snip=$build/expected/snippets
  out_txt=$build/expected/output
else
  out_snip=$ex/snippets
  out_txt=$ex/output
  mkdir -p "$out_snip" "$out_txt"
  rm -f -- "$out_snip"/*.F90 "$out_txt"/*.txt
fi
mkdir -p "$build/bin" "$build/mod" "$run_dir" "$out_snip" "$out_txt"

shopt -s nullglob
sources=("$ex"/src/*.F90)
if [[ ${#sources[@]} -eq 0 ]]; then
  echo "docs_examples: no .F90 files in $ex/src" >&2
  exit 1
fi

markers='^ *!(run|region|endregion) '
dedent() {
  awk '{l[NR]=$0; if ($0 ~ /[^ ]/) {match($0, /^ */); if (m == "" || RLENGTH < m) m = RLENGTH}}
       END {for (i = 1; i <= NR; i++) print substr(l[i], m + 1)}' "$1"
}

for src in "${sources[@]}"; do
  name=$(basename "$src" .F90)
  grep -Ev "$markers" "$src" > "$out_snip/$name.F90" || true
  for region in $(sed -n 's/^ *!region \([A-Za-z0-9_-]*\).*/\1/p' "$src"); do
    awk -v r="$region" '$1 == "!endregion" && $2 == r {on = 0}
                        on && $0 !~ /^ *!(run|region|endregion) / {print}
                        $1 == "!region" && $2 == r {on = 1}' "$src" > "$build/region.F90"
    dedent "$build/region.F90" > "$out_snip/$name-$region.F90"
  done
done

for src in "${sources[@]}"; do
  name=$(basename "$src" .F90)
  "$fc" -cpp -std=f2018 -O2 -Wall -Wextra -Werror -fcheck=bounds,do,mem,pointer \
        -I"$lib/mod" -J"$build/mod" -o "$build/bin/$name" "$src" "$lib/libamos.a"
done

run_cmd() {
  local show=0 status=0
  if [[ "$1" == "-s" ]]; then show=1; shift; fi
  local id=$1; shift
  local cmd="$*"
  {
    printf '$ %s\n' "$cmd"
    (cd "$run_dir" && env -i HOME="$run_dir" PATH="$build/bin:/usr/bin:/bin" SHELL=/bin/bash LC_ALL=C \
                     LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" OMP_NUM_THREADS=1 GFORTRAN_UNBUFFERED_PRECONNECTED=y \
                     GFORTRAN_ERROR_BACKTRACE=0 bash -c "$cmd" < /dev/null 2>&1) || status=$?
    if [[ $show -eq 1 ]]; then printf '[exit status %d]\n' "$status"; fi
  } | sed -E -e "s|$run_dir|$home|g" > "$out_txt/$id.txt"
}

for src in "${sources[@]}"; do
  while IFS= read -r line; do
    line=${line#*!run }
    if [[ "${line%% *}" == "-s" ]]; then
      line=${line#-s }
      run_cmd -s "${line%% *}" "${line#* }"
    else
      run_cmd "${line%% *}" "${line#* }"
    fi
  done < <(grep -E '^ *!run ' "$src" || true)
done

if [[ $check_only -eq 1 ]]; then
  if ! diff -ruN "$ex/snippets" "$out_snip"; then
    echo "docs_examples: snippet drift detected (run: bash scripts/docs_examples.sh)" >&2
    exit 1
  fi
  if ! diff -ruN "$ex/output" "$out_txt"; then
    echo "docs_examples: output drift detected (run: bash scripts/docs_examples.sh)" >&2
    exit 1
  fi
  echo "docs_examples --check: verified ${#sources[@]} program(s) (0 byte drift)"
else
  echo "docs_examples: built and ran ${#sources[@]} program(s), $(ls "$out_txt"/*.txt | wc -l) capture(s)"
fi

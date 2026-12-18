#!/usr/bin/env bash
# Project release hook invoked automatically by scripts/release.sh:
#   scripts/release_hook.sh --check vX.Y.Z   pre-flight check (exit != 0 aborts release)
#   scripts/release_hook.sh vX.Y.Z           updates Python package manifests and prints
#                                            modified repo-relative paths on stdout.
set -euo pipefail

PYPROJECT="python/pyproject.toml"
INIT_PY="python/src/amos_vv/__init__.py"

die() {
  echo "release_hook.sh: $*" >&2
  exit 1
}

validate_tag() {
  local tag="$1"
  [[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] \
    || die "expected tag vX.Y.Z, got '${tag}'"
}

check_targets() {
  [[ -f "$PYPROJECT" ]] || die "missing ${PYPROJECT}"
  [[ -f "$INIT_PY" ]] || die "missing ${INIT_PY}"
  grep -Eq '^version = "[0-9]+\.[0-9]+\.[0-9]+"$' "$PYPROJECT" \
    || die "${PYPROJECT} has no canonical version = \"X.Y.Z\" line"
  grep -Eq '^__version__ = "[0-9]+\.[0-9]+\.[0-9]+"$' "$INIT_PY" \
    || die "${INIT_PY} has no canonical __version__ = \"X.Y.Z\" line"
}

if [[ $# -eq 2 && "$1" == "--check" ]]; then
  TAG="$2"
  validate_tag "$TAG"
  check_targets
  if [[ -x "python/.venv/bin/ruff" ]]; then
    (cd python && .venv/bin/ruff check . >&2 && .venv/bin/ruff format --check . >&2) \
      || die "Python ruff lint/format check failed (run 'make -C python fmt')"
  fi
  exit 0
fi

if [[ $# -eq 1 && "$1" != "--check" ]]; then
  TAG="$1"
  validate_tag "$TAG"
  check_targets
  VER="${TAG#v}"

  awk -v ver="$VER" \
    '!done && /^version = "[0-9]+\.[0-9]+\.[0-9]+"$/ { print "version = \"" ver "\""; done = 1; next } { print }' \
    "$PYPROJECT" > "${PYPROJECT}.tmp"
  mv "${PYPROJECT}.tmp" "$PYPROJECT"
  grep -q "^version = \"${VER}\"$" "$PYPROJECT" \
    || die "${PYPROJECT} version update verification failed"

  awk -v ver="$VER" \
    '!done && /^__version__ = "[0-9]+\.[0-9]+\.[0-9]+"$/ { print "__version__ = \"" ver "\""; done = 1; next } { print }' \
    "$INIT_PY" > "${INIT_PY}.tmp"
  mv "${INIT_PY}.tmp" "$INIT_PY"
  grep -q "^__version__ = \"${VER}\"$" "$INIT_PY" \
    || die "${INIT_PY} __version__ update verification failed"

  printf '%s\n' "$PYPROJECT" "$INIT_PY"
  exit 0
fi

die "usage: $0 [--check] vX.Y.Z"

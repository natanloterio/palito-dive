#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/dist}"
ARCH="${DEB_ARCH:-amd64}"
SKIP_BUILD=0

usage() {
  cat <<'EOF'
Usage: packaging/build-deb.sh [--skip-build]

Builds `palito-dive` with `--release --features live` and packages it as:
  dist/palito-dive_<version>_amd64.deb

Environment overrides:
  VERSION                    Override package version (default: from Cargo.toml)
  DEB_ARCH                   Override Debian architecture (default: amd64)
  OUT_DIR                    Override output directory (default: ./dist)
  BINDGEN_EXTRA_CLANG_ARGS   Additional flags passed to bindgen/libclang
EOF
}

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; usage >&2; exit 2 ;;
  esac
done

detect_version() {
  if [[ -n "${VERSION:-}" ]]; then
    printf '%s\n' "${VERSION#v}"
    return
  fi
  awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${REPO_ROOT}/Cargo.toml"
}

detect_bindgen_clang_args() {
  local extra_args=()
  local candidate=""

  if command -v clang >/dev/null 2>&1; then
    local clang_res
    clang_res="$(clang --print-resource-dir 2>/dev/null || true)"
    if [[ -n "$clang_res" && -d "${clang_res}/include" ]]; then
      extra_args+=("-isystem" "${clang_res}/include")
    fi
  fi

  if [[ ${#extra_args[@]} -eq 0 ]]; then
    for candidate in /usr/lib/clang/*/include /usr/lib/llvm-*/lib/clang/*/include; do
      if [[ -d "$candidate" ]]; then
        extra_args+=("-isystem" "$candidate")
        break
      fi
    done
  fi

  if command -v gcc >/dev/null 2>&1; then
    local gcc_inc
    gcc_inc="$(gcc -print-file-name=include 2>/dev/null || true)"
    if [[ -n "$gcc_inc" && "$gcc_inc" != "include" && -d "$gcc_inc" ]]; then
      extra_args+=("-isystem" "$gcc_inc")
    fi
  fi

  local multiarch_inc="/usr/include/x86_64-linux-gnu"
  if [[ -d "$multiarch_inc" ]]; then
    extra_args+=("-isystem" "$multiarch_inc")
  fi

  if [[ ${#extra_args[@]} -gt 0 ]]; then
    local joined="${extra_args[*]}"
    if [[ -n "${BINDGEN_EXTRA_CLANG_ARGS:-}" ]]; then
      export BINDGEN_EXTRA_CLANG_ARGS="${BINDGEN_EXTRA_CLANG_ARGS} ${joined}"
    else
      export BINDGEN_EXTRA_CLANG_ARGS="${joined}"
    fi
  fi
}

if ! command -v dpkg-deb >/dev/null 2>&1; then
  echo "Error: dpkg-deb is required to build .deb packages." >&2
  exit 1
fi

PKG_VERSION="$(detect_version)"
if [[ -z "$PKG_VERSION" ]]; then
  echo "Error: failed to determine package version from Cargo.toml." >&2
  exit 1
fi

detect_bindgen_clang_args
echo "Using BINDGEN_EXTRA_CLANG_ARGS=${BINDGEN_EXTRA_CLANG_ARGS:-<unset>}"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  echo "Building palito-dive (${PKG_VERSION}) with --release --features live..."
  (cd "${REPO_ROOT}" && cargo build --release --features live)
fi

BIN_PATH="${REPO_ROOT}/target/release/palito-dive"
DESKTOP_SRC="${REPO_ROOT}/packaging/palito-dive.desktop"
CONFIG_SRC="${REPO_ROOT}/palito.example.toml"

for required in "$BIN_PATH" "$DESKTOP_SRC" "$CONFIG_SRC"; do
  if [[ ! -f "$required" ]]; then
    echo "Error: required file not found: $required" >&2
    exit 1
  fi
done

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

PKG_NAME="palito-dive_${PKG_VERSION}_${ARCH}"
PKG_ROOT="${STAGE_DIR}/${PKG_NAME}"

mkdir -p "${PKG_ROOT}/DEBIAN"
install -Dm755 "$BIN_PATH" "${PKG_ROOT}/usr/bin/palito-dive"
install -Dm644 "$DESKTOP_SRC" "${PKG_ROOT}/usr/share/applications/palito-dive.desktop"
install -Dm644 "$CONFIG_SRC" "${PKG_ROOT}/etc/palito-dive/palito.example.toml"

INSTALLED_SIZE_KB="$(du -sk "${PKG_ROOT}/usr" "${PKG_ROOT}/etc" | awk '{ sum += $1 } END { print sum }')"

cat > "${PKG_ROOT}/DEBIAN/control" <<EOF
Package: palito-dive
Version: ${PKG_VERSION}
Section: utils
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_SIZE_KB}
Maintainer: Natan Loterio <natan@loterio.dev>
Depends: libc6, libpipewire-0.3-0 | libpipewire-0.3-0t64, libasound2 | libasound2t64
Homepage: https://github.com/natanloterio/palito-dive
Description: Local desktop automation agent powered by Palito
 100% local real-time desktop automation agent powered by Palito.
 Sees your screen, listens to voice or text commands, and controls your
 desktop locally with zero cloud dependencies.
EOF

cat > "${PKG_ROOT}/DEBIAN/conffiles" <<'EOF'
/etc/palito-dive/palito.example.toml
EOF

chmod 0755 "${PKG_ROOT}/DEBIAN"
chmod 0644 "${PKG_ROOT}/DEBIAN/control" "${PKG_ROOT}/DEBIAN/conffiles"

mkdir -p "${OUT_DIR}"
DEB_PATH="${OUT_DIR}/${PKG_NAME}.deb"

echo "Assembling ${DEB_PATH}..."
dpkg-deb --build --root-owner-group "${PKG_ROOT}" "${DEB_PATH}"

echo "Verifying ${DEB_PATH}..."
dpkg-deb --info "${DEB_PATH}"
CONTENTS="$(dpkg-deb --contents "${DEB_PATH}")"
printf '%s\n' "$CONTENTS"

for expected in \
  "./usr/bin/palito-dive" \
  "./usr/share/applications/palito-dive.desktop" \
  "./etc/palito-dive/palito.example.toml"; do
  if ! printf '%s\n' "$CONTENTS" | grep -qF "$expected"; then
    echo "Error: expected file missing from .deb archive: $expected" >&2
    exit 1
  fi
done

echo "Successfully built and verified ${DEB_PATH}"

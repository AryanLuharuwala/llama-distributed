#!/usr/bin/env sh
# install.sh — one-shot installer, hosted by the dashboard.
#
# Usage:
#   curl -fsSL https://<your-dashboard>/install.sh | sh -s -- --pair <distpool://url>
#
# Or the legacy two-arg form (--token ... --server wss://...) which the
# dashboard still mints for older one-liners.
#
# Detects OS + arch, downloads the matching release tarball from GitHub,
# extracts it, and runs the platform installer.  Windows users run
# install.ps1 instead.

set -eu

GITHUB_REPO="${GITHUB_REPO:-AryanLuharuwala/llama-distributed}"
VERSION="${VERSION:-latest}"
# DIST_SERVER, when set, points at a control-plane that proxies release
# downloads — lets the installer work on LAN-only networks and keeps the
# rig from hitting the GitHub API on every install.  Injected by the server
# when it serves this script; empty otherwise (→ fall back to GitHub).
DIST_SERVER="${DIST_SERVER:-}"
PAIR=""
TOKEN=""
SERVER=""
WITH_COMFYUI=""

while [ $# -gt 0 ]; do
  case "$1" in
    --pair)         PAIR="$2"; shift 2 ;;
    --token)        TOKEN="$2"; shift 2 ;;
    --server)       SERVER="$2"; shift 2 ;;
    --version)      VERSION="$2"; shift 2 ;;
    --repo)         GITHUB_REPO="$2"; shift 2 ;;
    --with-comfyui) WITH_COMFYUI=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$PAIR" ] && [ -z "$TOKEN" ]; then
  echo "error: --pair <distpool://url>   (or legacy --token <t> [--server <ws-url>])" >&2
  exit 2
fi

os="$(uname -s | tr '[:upper:]' '[:lower:]')"
arch="$(uname -m)"

case "$os" in
  linux)  target_os="linux" ;;
  darwin) target_os="macos" ;;
  *) echo "unsupported OS: $os (use windows-install.ps1 on Windows)" >&2; exit 1 ;;
esac

case "$arch" in
  x86_64|amd64)   target_arch="x86_64" ;;
  arm64|aarch64)  target_arch="arm64"  ;;
  *) echo "unsupported arch: $arch" >&2; exit 1 ;;
esac

# Pick the right variant: default to CPU, upgrade if an accelerator is present.
variant="cpu"
if [ "$target_os" = "linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
  variant="cuda"
fi
if [ "$target_os" = "macos" ] && [ "$target_arch" = "arm64" ]; then
  variant="metal"
fi

target="${target_os}-${target_arch}-${variant}"
echo "[install] detected target: $target"

# Resolve download URL.  Preference order:
#   1. ${DIST_SERVER}/releases/<target>.tar.gz  (control-plane proxy; no
#      GitHub hop from the rig, works offline / behind NAT)
#   2. GitHub Releases (public, direct)
if [ -n "$DIST_SERVER" ]; then
  asset="${target}.tar.gz"
  url="${DIST_SERVER%/}/releases/${asset}"
  echo "[install] using control-plane proxy $url"
else
  if [ "$VERSION" = "latest" ]; then
    # /releases/latest skips prereleases — try it first, then fall back to the
    # newest release (including prereleases) so dev builds still install.
    tag="$(curl -fsSL "https://api.github.com/repos/${GITHUB_REPO}/releases/latest" 2>/dev/null |
           sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n1)"
    if [ -z "$tag" ]; then
      tag="$(curl -fsSL "https://api.github.com/repos/${GITHUB_REPO}/releases?per_page=1" 2>/dev/null |
             sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n1)"
    fi
    [ -n "$tag" ] || { echo "could not resolve latest release" >&2; exit 1; }
    VERSION="$tag"
  fi

  asset="llama-distributed-${VERSION}-${target}.tar.gz"
  url="https://github.com/${GITHUB_REPO}/releases/download/${VERSION}/${asset}"
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "[install] fetching $url"
# Bounded fetch: fail fast with an actionable message instead of hanging
# forever when the release doesn't exist yet (the common first-run case on a
# fresh control plane that hasn't published binaries).
#   --connect-timeout: give up on a dead host quickly
#   --max-time:        overall ceiling for the whole download
#   --retry:           ride out transient blips
if ! curl -fSL --connect-timeout 10 --max-time 600 --retry 2 --retry-delay 2 \
        "$url" -o "$tmp/$asset"; then
  echo >&2
  echo "[install] could not download a prebuilt binary from:" >&2
  echo "          $url" >&2
  echo >&2
  echo "  This usually means no release has been published for this target yet." >&2
  echo "  You can build from source instead (needs cmake + a compiler + your GPU SDK):" >&2
  echo >&2
  echo "      git clone https://github.com/${GITHUB_REPO}.git" >&2
  echo "      cd llama-distributed && ./scripts/install/build.sh --accel auto" >&2
  echo >&2
  echo "  Then re-run this installer pointed at the local build, or run:" >&2
  echo "      gpunet doctor      # tells you exactly what's missing" >&2
  exit 1
fi

echo "[install] extracting"
tar -xzf "$tmp/$asset" -C "$tmp"
# Tarball has a single versioned top-level dir (llama-distributed-<tag>-<target>);
# resolve it by listing rather than reconstructing the name so this works for
# both the GitHub-direct and the control-plane-proxied paths.
pkg="$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -n1)"
[ -n "$pkg" ] || { echo "extracted tarball had no top-level dir" >&2; exit 1; }

echo "[install] running platform installer"
extra=""
[ -n "$WITH_COMFYUI" ] && extra="--with-comfyui"
if [ -n "$PAIR" ]; then
  sh "$pkg/scripts/install/${target_os}-install.sh" install --pair "$PAIR" $extra
else
  args="install --token $TOKEN"
  [ -n "$SERVER" ] && args="$args --server $SERVER"
  sh "$pkg/scripts/install/${target_os}-install.sh" $args $extra
fi

echo "[install] done."

# Self-check: tell the user in plain terms whether the rig is actually ready,
# rather than leaving them to discover a missing dep at first connect. Best
# effort — never fail the install just because doctor is unhappy.
if command -v gpunet >/dev/null 2>&1; then
  echo "[install] running 'gpunet doctor' to confirm readiness…"
  gpunet doctor || true
fi

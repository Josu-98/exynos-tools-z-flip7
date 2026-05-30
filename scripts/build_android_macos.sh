#!/usr/bin/env zsh

set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/env_android_macos.sh"

cmake --build "$repo_root/build-android" -j

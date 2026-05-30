#!/usr/bin/env zsh

set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/env_android_macos.sh"

adb logcat -v time VortekXclipse:I Vulkan:I vulkan:I DEBUG:I '*:S'

#!/usr/bin/env zsh

set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/env_android_macos.sh"

adb shell setprop debug.vulkan.layers ""
adb shell setprop debug.vulkan.layer_path ""

echo "Disabled debug Vulkan layer properties."

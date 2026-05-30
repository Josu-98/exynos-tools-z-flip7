#!/usr/bin/env zsh

set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/env_android_macos.sh"

target_dir="${1:-/data/local/tmp/vortek_xclipse}"
layer_so="$repo_root/build-android/libVkLayer_VortekXclipse.so"
layer_json="$repo_root/build-android/VkLayer_vortek_xclipse.json"

if [[ ! -f "$layer_so" || ! -f "$layer_json" ]]; then
  echo "Build artifacts are missing. Run scripts/configure_android_macos.sh and scripts/build_android_macos.sh first." >&2
  exit 1
fi

adb shell mkdir -p "$target_dir"
adb push "$layer_so" "$target_dir/"
adb push "$layer_json" "$target_dir/"
adb shell setprop debug.vulkan.layer_path "$target_dir"
adb shell setprop debug.vulkan.layers VK_LAYER_VORTEK_XCLIPSE

echo "Deployed Vulkan layer to $target_dir"
echo "Enabled: debug.vulkan.layers=VK_LAYER_VORTEK_XCLIPSE"

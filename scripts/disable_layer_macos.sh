#!/usr/bin/env zsh

set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/env_android_macos.sh"

adb shell 'setprop debug.vulkan.layers ""'
adb shell 'setprop debug.vulkan.layer_path ""'
adb shell settings delete global enable_gpu_debug_layers
adb shell settings delete global gpu_debug_app
adb shell settings delete global gpu_debug_layers
adb shell settings delete global gpu_debug_layer_app
adb shell settings delete global gpu_debug_layers_gles

echo "Disabled debug Vulkan layer properties."

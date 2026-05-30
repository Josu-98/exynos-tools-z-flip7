#!/usr/bin/env zsh

set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/env_android_macos.sh"

cmake --fresh -S "$repo_root" -B "$repo_root/build-android" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-26 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DEXYNOS_LAYER_USE_LOCAL_VULKAN_REPOS=OFF \
  -DEXYNOS_LAYER_USE_SUBMODULE_DEPS=ON

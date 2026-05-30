#!/usr/bin/env zsh
# Source this file before building the Android layer on macOS:
#   source scripts/env_android_macos.sh

set -e

export ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
export ANDROID_SDK_ROOT="${ANDROID_SDK_ROOT:-$ANDROID_HOME}"

if [[ -z "${ANDROID_NDK_HOME:-}" ]]; then
  if [[ -d "$ANDROID_HOME/ndk" ]]; then
    latest_ndk="$(find "$ANDROID_HOME/ndk" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1)"
    if [[ -n "$latest_ndk" ]]; then
      export ANDROID_NDK_HOME="$latest_ndk"
    fi
  fi
fi

if [[ -z "${ANDROID_NDK_HOME:-}" || ! -d "$ANDROID_NDK_HOME" ]]; then
  echo "ANDROID_NDK_HOME is not set and no NDK was found under $ANDROID_HOME/ndk" >&2
  return 1 2>/dev/null || exit 1
fi

shader_tools_dir=""
for candidate in \
  "$ANDROID_NDK_HOME/shader-tools/darwin-arm64" \
  "$ANDROID_NDK_HOME/shader-tools/darwin-x86_64"; do
  if [[ -x "$candidate/glslc" ]]; then
    shader_tools_dir="$candidate"
    break
  fi
done

if [[ -z "$shader_tools_dir" ]]; then
  echo "glslc was not found under $ANDROID_NDK_HOME/shader-tools" >&2
  return 1 2>/dev/null || exit 1
fi

export PATH="$ANDROID_HOME/platform-tools:$ANDROID_HOME/cmdline-tools/latest/bin:$shader_tools_dir:/opt/homebrew/bin:$PATH"

echo "Android SDK: $ANDROID_HOME"
echo "Android NDK: $ANDROID_NDK_HOME"
echo "glslc:       $shader_tools_dir/glslc"

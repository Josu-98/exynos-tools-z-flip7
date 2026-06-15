#!/usr/bin/env zsh

set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/env_android_macos.sh"

release_name="${1:-Vortek_Xclipse_ZFlip7_dev}"
display_version="${2:-dev}"
dist_dir="$repo_root/dist"
release_dir="$dist_dir/$release_name"
zip_path="$dist_dir/$release_name.zip"
backend_path="$release_dir/vulkan.samsung.so"
hal_so="$repo_root/build-android/libVortekXclipseHal.so"
layer_so="$repo_root/build-android/libVkLayer_VortekXclipse.so"
layer_json="$repo_root/build-android/VkLayer_vortek_xclipse.json"

if [[ ! -f "$hal_so" || ! -f "$layer_so" || ! -f "$layer_json" ]]; then
  echo "Build artifacts are missing. Run scripts/configure_android_macos.sh and scripts/build_android_macos.sh first." >&2
  exit 1
fi

rm -rf "$release_dir" "$zip_path"
mkdir -p "$release_dir"

cat > "$release_dir/meta.json" <<JSON
{
  "schemaVersion": 1,
  "name": "Vortek Xclipse Z Flip7 ${display_version}",
  "description": "Samsung Xclipse standalone Vulkan shim with Vortek pipeline and compatibility hooks.",
  "author": "Vortek / ExynosTools",
  "packageVersion": "${display_version}",
  "vendor": "SAMSUNG",
  "driverVersion": "Vortek Xclipse ${display_version} shim over Samsung Vulkan",
  "minApi": 35,
  "libraryName": "libVortekXclipseHal.so",
  "layerLibrary": "libVkLayer_VortekXclipse.so"
}
JSON
cp "$layer_json" "$release_dir/VkLayer_vortek_xclipse.json"
cp "$hal_so" "$release_dir/libVortekXclipseHal.so"
cp "$layer_so" "$release_dir/libVkLayer_VortekXclipse.so"

adb pull /vendor/lib64/hw/vulkan.samsung.so "$backend_path"

(
  cd "$release_dir"
  zip -q -r "$zip_path" meta.json VkLayer_vortek_xclipse.json vulkan.samsung.so libVortekXclipseHal.so libVkLayer_VortekXclipse.so
)

echo "RELEASE_DIR=$release_dir"
echo "RELEASE_ZIP=$zip_path"

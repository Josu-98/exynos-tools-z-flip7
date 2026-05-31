# Registro de Acciones Z Flip7 / Xclipse

Ultima actualizacion: 30 de mayo de 2026.

## 1. Reconocimiento inicial del repo

Se confirmo que el fork esta en:

```text
/Users/josu_id/Documents/Driver Z Flip7/exynos-tools-z-flip7
```

El proyecto es una capa Vulkan/compatibility wrapper, no un driver kernel ni un driver Mesa completo.

Archivos relevantes identificados:

- `src/layer/layer_entry.cpp`
- `src/layer/layer_telemetry.cpp`
- `src/layer/layer_pipeline_selection.cpp`
- `src/layer/layer_compute_runtime.cpp`
- `src/layer/layer_settings_types.h`
- `docs/XCLIPSE_COMPAT_MATRIX.md`
- `docs/VORTEK_ADAPTATION_ANALYSIS.md`

Observacion importante:

- el proyecto ya intercepta `vkCreateGraphicsPipelines`
- ya tiene sanitizacion parcial de pipelines graficos
- ya tiene telemetria BCn/decode/copy
- todavia no tiene telemetria centrada en shader storm/cache poisoning

## 2. Cambio de diagnostico

El problema reportado no es principalmente "el juego no rinde mejor".

El problema real observado en Eden es:

- compilacion de 400+ shaders en una escena tranquila de Zelda BotW
- crash al mover camara/personaje
- posible corrupcion de shader cache si se guarda cache persistente
- necesidad de borrar cache para poder abrir el juego de nuevo

Conclusion:

- el foco pasa de BCn/performance a pipeline/shader/cache stability.

## 3. Setup del entorno macOS/Codex

Se verifico que Android Studio y SDK estaban instalados en:

```text
/Users/josu_id/Library/Android/sdk
```

Se encontro:

```text
NDK:   /Users/josu_id/Library/Android/sdk/ndk/29.0.14206865
adb:   /Users/josu_id/Library/Android/sdk/platform-tools/adb
glslc: /Users/josu_id/Library/Android/sdk/ndk/29.0.14206865/shader-tools/darwin-x86_64/glslc
ninja: /opt/homebrew/bin/ninja
```

Se agregaron scripts macOS:

- `scripts/env_android_macos.sh`
- `scripts/configure_android_macos.sh`
- `scripts/build_android_macos.sh`
- `scripts/deploy_layer_macos.sh`
- `scripts/disable_layer_macos.sh`
- `scripts/logcat_layer_macos.sh`
- `scripts/package_driver_macos.sh`

Tambien se agrego:

- `exports.map`
- `.gitignore`

## 4. Dependencias Vulkan

El configure inicial fallo por dependencias faltantes:

- `Vulkan-Headers`
- `Vulkan-Utility-Libraries`

Se descargaron localmente en:

```text
external/Vulkan-Headers
external/Vulkan-Utility-Libraries
```

Estos folders quedaron ignorados por Git.

Problema posterior:

- CMake uso inicialmente headers Vulkan del NDK, pero `Vulkan-Utility-Libraries` esperaba tipos Vulkan 1.4.

Solucion:

- se cambio `scripts/configure_android_macos.sh` para usar `cmake --fresh`
- se forzo el uso de `external/Vulkan-Headers`

## 5. Primer build Android

Se consiguio compilar:

```text
build-android/libVkLayer_VortekXclipse.so
build-android/VkLayer_vortek_xclipse.json
```

Hubo un fallo de link inicial:

```text
ld.lld: error: cannot find version script exports.map
```

Solucion:

- se agrego `exports.map`
- se exportaron las entrypoints Vulkan layer necesarias:
  - `vkEnumerateInstanceLayerProperties`
  - `vkEnumerateDeviceLayerProperties`
  - `vkEnumerateInstanceExtensionProperties`
  - `vkEnumerateDeviceExtensionProperties`
  - `vkGetInstanceProcAddr`
  - `vkGetDeviceProcAddr`
  - `vkNegotiateLoaderLayerInterfaceVersion`

Luego el build paso correctamente.

## 6. Verificacion ADB

Se confirmo que el telefono conectado es:

```text
SM-F766B
```

ADB ve el dispositivo como:

```text
R5CY90XQS4J device product:b7sxxx model:SM_F766B device:b7s
```

## 7. Intento de carga como Vulkan debug layer

Se deployo la capa a:

```text
/data/local/tmp/vortek_xclipse
```

Se intentaron propiedades:

```text
debug.vulkan.layer_path=/data/local/tmp/vortek_xclipse
debug.vulkan.layers=VK_LAYER_VORTEK_XCLIPSE
```

Tambien se probaron settings globales de GPU debug layers:

```text
enable_gpu_debug_layers=1
gpu_debug_app=dev.eden.eden_emulator
gpu_debug_layers=VK_LAYER_VORTEK_XCLIPSE
```

Resultado:

- Eden no descubrio la capa desde `/data/local/tmp`.
- Android busco layers solo en los directorios nativos del APK de Eden.
- Se cargo `VK_LAYER_KHRONOS_validation` incluido por Eden.
- En un intento, HWUI crasheo con:

```text
Assertion failed: err < 0
```

Se limpiaron las propiedades despues del fallo.

Conclusion:

- la ruta de debug layers de Android no es una base fiable en este telefono/build para Eden.

## 8. Primer driver zip para Eden

Se creo un paquete driver zip con:

```text
meta.json
VkLayer_vortek_xclipse.json
vulkan.samsung.so
libVkLayer_VortekXclipse.so
```

El backend Samsung se extrajo desde:

```text
/vendor/lib64/hw/vulkan.samsung.so
```

Zip creado:

```text
dist/Vortek_Xclipse_ZFlip7_pipeline_dev.zip
```

Se copio al telefono:

```text
/sdcard/Download/Vortek_Xclipse_ZFlip7_pipeline_dev.zip
```

Resultado despues de importarlo en Eden:

- Eden reporto correctamente el driver Samsung:

```text
Vulkan Driver: - 24.0.542
Vulkan API Version: - 1.3.279
```

- No aparecieron logs `VortekXclipse`.

Conclusion:

- Eden acepto el driver zip, pero solo cargo `vulkan.samsung.so`.
- `layerLibrary` y `layerName` en `meta.json` no fueron usados.

## 9. Inspeccion del codigo fuente de Eden

Se clono una copia temporal de Eden en:

```text
/private/tmp/eden-mirror
```

Archivos inspeccionados:

- `src/android/app/src/main/java/org/yuzu/yuzu_emu/utils/GpuDriverMetadata.kt`
- `src/android/app/src/main/java/org/yuzu/yuzu_emu/utils/GpuDriverHelper.kt`
- `src/android/app/src/main/jni/native.cpp`

Hallazgos:

- `GpuDriverMetadata` solo parsea `libraryName`.
- Eden ignora `layerLibrary` y `layerName`.
- Eden llama `adrenotools_open_libvulkan(...)` con un solo `custom_driver_name`.

Esto explica por que el sidecar layer no se cargaba.

## 10. Modo standalone shim

Se modifico `src/layer/layer_entry.cpp` para permitir un modo standalone:

- si no hay `VkLayerInstanceCreateInfo` en `pNext`, la libreria asume que fue cargada como driver directo
- intenta abrir `vulkan.samsung.so` desde el mismo directorio que `libVkLayer_VortekXclipse.so`
- obtiene `vkGetInstanceProcAddr` del backend
- usa esa ruta para reenviar `vkCreateInstance`
- en `vkCreateDevice`, si no hay chain de loader layer, usa `vkGetDeviceProcAddr` del backend

Se agrego export:

```text
vk_icdGetInstanceProcAddr
```

Se creo un nuevo zip:

```text
dist/Vortek_Xclipse_ZFlip7_standalone_shim.zip
```

Se copio al telefono:

```text
/sdcard/Download/Vortek_Xclipse_ZFlip7_standalone_shim.zip
```

Nuevo `meta.json` usa:

```json
"libraryName": "libVkLayer_VortekXclipse.so"
```

## 11. Prueba del standalone shim en Eden

Despues de importar y seleccionar el nuevo driver en Eden, se lanzo Eden y se capturo logcat.

Resultado:

- no aparecieron logs `VortekXclipse`
- Eden siguio mostrando Samsung/XGL:

```text
Vulkan Driver: - 24.0.542
Vulkan API Version: - 1.3.279
```

## 12. Causa probable: gate Adreno/KGSL

El codigo de Eden contiene:

```cpp
SupportsCustomDriver() {
    return android_get_device_api_level() >= 28 && access("/dev/kgsl-3d0", F_OK) == 0;
}
```

Se verifico en el Z Flip7:

```text
ls: /dev/kgsl-3d0: No such file or directory
```

Conclusion:

- Eden tiene su ruta de custom driver gateada por KGSL/Adreno.
- En Xclipse, aunque el driver aparezca o pueda seleccionarse en UI, la ruta real puede caer al driver del sistema.

## 13. Estado actual

Completado:

- entorno de build Android funcional
- scripts macOS/Codex
- build de la capa
- package de driver zip
- extraccion de backend Samsung
- intento de debug layer Android
- intento de sidecar layer en driver zip
- intento de standalone shim
- diagnostico de Eden/adrenotools/KGSL

Pendiente inmediato:

- probar el standalone shim fuera de Eden con una APK Vulkan minima o harness controlado
- decidir si parchear/build de Eden para permitir custom driver en Samsung/Xclipse
- una vez cargue la capa, implementar telemetria pipeline/cache

## 14. Comandos utiles

Configurar:

```zsh
scripts/configure_android_macos.sh
```

Compilar:

```zsh
scripts/build_android_macos.sh
```

Empaquetar driver:

```zsh
scripts/package_driver_macos.sh Vortek_Xclipse_ZFlip7_standalone_shim
```

Copiar zip al telefono:

```zsh
adb push dist/Vortek_Xclipse_ZFlip7_standalone_shim.zip /sdcard/Download/
```

Limpiar logcat:

```zsh
adb logcat -c
```

Lanzar Eden:

```zsh
adb shell monkey -p dev.eden.eden_emulator 1
```

Filtrar logs:

```zsh
adb logcat -d -v time -e 'VortekXclipse|Standalone backend|standalone-driver|YuzuNative|Vulkan Driver|XGL|vulkan|driver|dlopen'
```

## 15. Fix del modo ICD standalone en Eden Debug

Despues de seleccionar el driver como global en Eden Debug, BotW empezo a fallar instantaneamente con:

```text
CreateDevice: Invalid device index 0!
Failed to initialize system (Error 5)!
```

Se capturaron tombstones `18` a `21` y logs en:

```text
/Users/josu_id/Documents/Driver Z Flip7/logs/crash_2026-05-30_instant_driver/
```

El log confirmo que el launch del juego ya no caia al driver del sistema:

```text
loading custom driver: /data/data/dev.eden.eden_emulator.relWithDebInfo/files/gpu_driver/libVkLayer_VortekXclipse.so
```

La causa probable era que el shim standalone recibia metadata de cadena de layers del loader Vulkan de Android y se comportaba como layer normal, no como ICD/shim de driver. Eso dejaba la enumeracion de `VkPhysicalDevice` vacia.

Cambio aplicado:

```text
src/layer/layer_entry.cpp
```

- se agrego `g_loaded_through_icd_entry`
- `vk_icdGetInstanceProcAddr` marca la ruta ICD
- `layer_CreateInstance` fuerza el modo standalone cuando entra por ICD y abre `vulkan.samsung.so` desde el mismo directorio

Build completado:

```zsh
scripts/build_android_macos.sh
```

Package generado:

```text
dist/Vortek_Xclipse_ZFlip7_icd_standalone_fix.zip
```

Se instalo en Eden Debug:

```text
/sdcard/Android/data/dev.eden.eden_emulator.relWithDebInfo/files/gpu_drivers/Vortek_Xclipse_ZFlip7_icd_standalone_fix.zip
/data/user/0/dev.eden.eden_emulator.relWithDebInfo/files/gpu_driver/
```

Y se actualizo `config.ini`:

```text
driver_path=/storage/emulated/0/Android/data/dev.eden.eden_emulator.relWithDebInfo/files/gpu_drivers/Vortek_Xclipse_ZFlip7_icd_standalone_fix.zip
```

Verificacion tras relanzar Eden Debug:

```text
[ZFlip7Driver] Custom Vulkan driver load succeeded
Vulkan Driver: - 24.0.542
```

Siguiente paso: lanzar BotW otra vez y comprobar si desaparece `Invalid device index 0`. Si desaparece, el proximo crash/log ya corresponde a una ruta Vortek/Xclipse mas real.

## 16. Segundo fix: entrypoints Vulkan exportados

La prueba posterior al fix ICD siguio fallando con:

```text
CreateDevice: Invalid device index 0!
```

Se verifico que el binario instalado coincidia con el build local, asi que no era un problema de instalacion. El problema encontrado fue el `exports.map`: aunque se agregaron wrappers en el codigo, el linker seguia ocultando simbolos como `vkCreateInstance` y `vkEnumeratePhysicalDevices`.

Cambios:

```text
src/layer/layer_entry.cpp
exports.map
```

Se agregaron y exportaron wrappers directos para entrypoints clave:

```text
vkCreateInstance
vkDestroyInstance
vkEnumeratePhysicalDevices
vkCreateDevice
vkDestroyDevice
vkGetPhysicalDeviceFeatures*
vkGetPhysicalDeviceFormatProperties*
vkGetPhysicalDeviceImageFormatProperties*
```

Verificacion:

```text
nm -D build-android/libVkLayer_VortekXclipse.so
```

Ahora muestra `T vkCreateInstance`, `T vkEnumeratePhysicalDevices`, `T vkCreateDevice`, etc.

Package generado:

```text
dist/Vortek_Xclipse_ZFlip7_exported_entrypoints_fix.zip
```

Se instalo en Eden Debug y se actualizo:

```text
driver_path=/storage/emulated/0/Android/data/dev.eden.eden_emulator.relWithDebInfo/files/gpu_drivers/Vortek_Xclipse_ZFlip7_exported_entrypoints_fix.zip
```

Verificacion de arranque:

```text
[ZFlip7Driver] Custom Vulkan driver load succeeded
Vulkan Driver: - 24.0.542
```

Siguiente prueba: lanzar BotW con este package y revisar si `Invalid device index 0` desaparece.

## 17. Prueba del fix de entrypoints y conclusion HAL

Se probo BotW con:

```text
Vortek_Xclipse_ZFlip7_exported_entrypoints_fix.zip
```

El juego sigue fallando al cargar:

```text
Render.Vulkan <Error> renderer_vulkan.cpp:98:CreateDevice: Invalid device index 0!
RendererVulkan: Vulkan initialization failed with error: VK_ERROR_INITIALIZATION_FAILED
Core <Critical> core/core.cpp:338:Load: Failed to initialize system (Error 5)!
```

Los artefactos quedaron en:

```text
/Users/josu_id/Documents/Driver Z Flip7/logs/crash_2026-05-30_latest_exported_entrypoints/
```

Se verifico que el binario instalado coincide con el build local:

```text
17a38911b6ff75f407b3ddbd3f440cea085f4efe6377695524780235dc24ac7e
```

Nueva conclusion: el problema ya no parece ser solo falta de entrypoints Vulkan exportados. Android no carga el driver Vulkan como un ICD de escritorio; lo carga como Android Vulkan HAL. `vulkan.samsung.so` exporta `HMI`, pero `libVkLayer_VortekXclipse.so` no. Por eso, cuando adrenotools redirige `vulkan.samsung.so` hacia el layer, Android probablemente rechaza la libreria como HAL y usa el stub HAL, que enumera cero dispositivos fisicos.

Siguiente direccion recomendada:

```text
crear un shim HAL real, por ejemplo libVortekXclipseHal.so,
que exporte HMI, abra el HMI de vulkan.samsung.so y devuelva un hwvulkan_device_t envuelto.
```

Plan detallado:

```text
/Users/josu_id/Documents/Driver Z Flip7/docs/ZFLIP7_NEXT_COURSE_OF_ACTION_2026-05-30.md
```

## 18. Primer HAL shim real y prueba BotW

Se implemento el primer shim HAL Android:

```text
src/hal/android_hwvulkan_compat.h
src/hal/vortek_hwvulkan_hal.cpp
```

Tambien se agrego un target nuevo en CMake:

```text
libVortekXclipseHal.so
```

El package generado fue:

```text
dist/Vortek_Xclipse_ZFlip7_hal_forwarder_01.zip
```

Contenido verificado:

```text
meta.json
VkLayer_vortek_xclipse.json
vulkan.samsung.so
libVortekXclipseHal.so
libVkLayer_VortekXclipse.so
```

`meta.json` ahora apunta a un HAL real:

```json
{
  "libraryName": "libVortekXclipseHal.so",
  "layerLibrary": "libVkLayer_VortekXclipse.so"
}
```

Verificacion local:

```text
nm -D build-android/libVortekXclipseHal.so
000000000004a428 D HMI
```

Se instalo en Eden Debug y se actualizo:

```text
driver_path=/storage/emulated/0/Android/data/dev.eden.eden_emulator.relWithDebInfo/files/gpu_drivers/Vortek_Xclipse_ZFlip7_hal_forwarder_01.zip
```

Resultado de la prueba:

```text
VortekHal: open requested: id=vk0
VortekHal: Loading Samsung Vulkan HAL backend from /data/data/dev.eden.eden_emulator.relWithDebInfo/files/gpu_driver/vulkan.samsung.so
VortekHal: Backend HMI loaded: id=vulkan name=SGPU Vulkan Driver api=0x1
VortekHal: backend open result=0
```

BotW avanzo mas que antes y llego a la zona donde antes fallaba. El error `Invalid device index 0` desaparecio.

Nuevo crash:

```text
Fatal signal 11 (SIGSEGV), code 2 (SEGV_ACCERR), tid VkPipelineBuild
```

Backtrace principal:

```text
vulkan.samsung.so
Vulkan::vk::Device::CreateGraphicsPipeline(...)
Vulkan::GraphicsPipeline::MakePipeline(...)
Common::StatefulThreadWorker(...)
```

Artefactos guardados:

```text
/Users/josu_id/Documents/Driver Z Flip7/logs/crash_2026-05-30_hal_forwarder_pipelinebuild_01/
```

Conclusion nueva:

```text
El bootstrap HAL esta resuelto. Ahora el crash es una ruta real de creacion de pipelines dentro de Samsung Vulkan.
```

Detalle importante: el tombstone mapea `libVortekXclipseHal.so` y `vulkan.samsung.so`, pero no mapea `libVkLayer_VortekXclipse.so`. Esto significa que el package ya carga como HAL, pero la capa Vortek aun no esta insertada en el flujo Vulkan. El siguiente paso debe ser envolver las funciones de `hwvulkan_device_t` desde el HAL, o hacer que Eden active explicitamente la layer.

# Objetivos del Proyecto Z Flip7 / Xclipse

Fecha de inicio: 30 de mayo de 2026.

## 1. Contexto

Este fork de ExynosTools parte de una capa Vulkan experimental para GPUs Samsung Xclipse. El objetivo original era comprobar por que el paquete actual no produce una diferencia perceptible en emuladores como Eden o Vita3K en el Samsung Galaxy Z Flip7.

La investigacion cambio el foco: el problema principal observado no parece ser rendimiento bruto ni decodificacion BCn, sino estabilidad y comportamiento de cache de shaders/pipelines.

En Eden, con Zelda BotW, el Z Flip7 puede mostrar compilaciones de 400+ shaders en una escena tranquila del prologo, antes de controlar al personaje. Al mover la camara o el personaje, el juego puede crashear. Si la opcion de guardar shaders en memoria/cache esta activa, el cache puede quedar corrupto y el juego no vuelve a abrir hasta borrar dicho cache.

## 2. Objetivo principal actual

Construir una ruta de compatibilidad Vulkan para Xclipse que permita diagnosticar y mitigar crashes relacionados con:

- creacion masiva de pipelines
- cache de shaders/pipelines
- corrupcion de cache persistente
- estados Vulkan fragiles en el driver Samsung
- diferencias de comportamiento entre Snapdragon/Adreno y Xclipse

El primer objetivo no es mejorar FPS. El primer objetivo es conseguir estabilidad, visibilidad y reproducibilidad.

## 3. Hipotesis de trabajo

Las hipotesis actuales son:

- Eden puede estar generando demasiadas variantes de shader/pipeline en Xclipse.
- El driver Samsung puede ser sensible a ciertos estados de pipeline, `pNext`, especializacion, subgroup size, dynamic rendering o cache blobs.
- La cache persistente de Eden o del driver puede quedar en un estado invalido despues de un crash.
- El ExynosTools actual se centra sobre todo en BCn/image virtualization, por lo que no toca suficientemente el camino shader/pipeline.
- Eden en Android usa una ruta de drivers personalizados basada en `adrenotools`, pero su soporte esta gateado por `/dev/kgsl-3d0`, especifico de Qualcomm/Adreno.

## 4. Milestones

### Milestone A: entorno de desarrollo reproducible

Estado: completado.

Objetivos:

- compilar la capa para Android ARM64 desde macOS/Codex
- usar NDK, CMake, Ninja y `glslc`
- producir un `.so` y paquetes zip reproducibles
- tener ADB listo para deploy/logcat

### Milestone B: demostrar que nuestro codigo entra en la ruta Vulkan

Estado: bloqueado parcialmente por la ruta de carga de Eden.

Objetivos:

- ver logs `VortekXclipse` desde el proceso del emulador
- confirmar `mode=standalone-driver` o una ruta equivalente
- confirmar deteccion de Xclipse
- confirmar hooks de `vkCreateInstance`, `vkCreateDevice` y `vkCreateGraphicsPipelines`

Resultado actual:

- Android debug layers desde `/data/local/tmp` no son descubiertas por Eden en este dispositivo.
- El driver zip inicial fue aceptado por Eden, pero Eden solo cargo `vulkan.samsung.so`.
- Se creo un shim standalone para que Eden cargue `libVkLayer_VortekXclipse.so` como `libraryName`, pero Eden parece no activar la ruta custom-driver en este dispositivo porque no existe `/dev/kgsl-3d0`.

### Milestone C: prueba controlada fuera de Eden

Estado: siguiente paso recomendado.

Objetivo:

- crear o usar una APK Vulkan minima que cargue directamente nuestro shim standalone
- probar `vkCreateInstance`, `vkEnumeratePhysicalDevices`, `vkCreateDevice`
- verificar logs de la capa sin depender del loader interno de Eden

Esta prueba separa dos problemas:

- si nuestro shim funciona como driver Vulkan cargable
- si Eden permite o no cargarlo en Xclipse

### Milestone D: ruta Eden-compatible para Xclipse

Estado: pendiente.

Opciones:

- parchear Eden para permitir custom drivers en Samsung/Xclipse, no solo Adreno/KGSL
- crear un build local de Eden con soporte de carga custom driver sin gate KGSL
- modificar la ruta de carga para aceptar `libVkLayer_VortekXclipse.so` como shim de driver

### Milestone E: telemetria de pipeline/cache

Estado: pendiente.

Una vez cargada la capa en el proceso correcto:

- contar `vkCreateShaderModule`
- contar `vkCreateGraphicsPipelines`
- contar `vkCreateComputePipelines`
- registrar `VkPipelineCache` usado por llamada
- registrar resultados por pipeline
- registrar tamanos de cache y llamadas a `vkGetPipelineCacheData`
- detectar device loss, fallos de pipeline y sesiones inseguras para persistencia

### Milestone F: modo cuarentena de cache/pipeline

Estado: pendiente.

Objetivos:

- evitar persistir cache si hubo fallos criticos
- opcionalmente ignorar/limpiar cache blobs sospechosos
- probar `pipelineCache = VK_NULL_HANDLE` para Eden
- crear perfiles conservadores por app, empezando por Eden

## 5. No objetivos por ahora

No se prioriza todavia:

- reescribir ExynosTools como driver Vulkan completo
- hacer un driver kernel
- adaptar IPC de Vortek
- optimizar BCn antes de confirmar que es la causa
- medir FPS antes de estabilizar carga, cache y pipelines

## 6. Criterio de exito inicial

El primer exito real sera un log desde Eden o una APK de prueba que demuestre:

```text
VortekXclipse: Standalone backend loaded ...
VortekXclipse: Application detected: mode=standalone-driver ...
VortekXclipse: Xclipse device detected ...
```

Despues de eso, el siguiente exito sera capturar contadores de shaders/pipelines durante la apertura de BotW en Eden.

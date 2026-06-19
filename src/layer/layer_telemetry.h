#pragma once

#include <cstdint>

#include "layer_pipeline_selection.h"

void maybe_log_decode_stats();

enum class BenchmarkDomain : uint32_t {
    DecodeCpu = 0,
    SpecialCopyCpu = 1,
    DecodeGpu = 2,
    SpecialCopyGpu = 3,
};

void record_microbenchmark_sample(
    BenchmarkDomain domain,
    DecoderShaderKind shader_kind,
    uint64_t duration_ns,
    uint32_t work_items,
    bool success);

struct DeviceDispatch;

bool begin_gpu_microbenchmark(
    VkDevice device,
    const DeviceDispatch& dispatch,
    float timestamp_period,
    VkCommandBuffer command_buffer,
    BenchmarkDomain domain,
    DecoderShaderKind shader_kind,
    uint32_t work_items,
    VkQueryPool* out_query_pool);

void end_gpu_microbenchmark(
    VkDevice device,
    const DeviceDispatch& dispatch,
    VkCommandBuffer command_buffer,
    VkQueryPool query_pool);

void collect_gpu_microbenchmarks(
    VkDevice device,
    const DeviceDispatch& dispatch,
    bool destroy_unready);

struct CopyImageRouteInfo;

// Bounded diagnostic logging for the magenta-texture investigation.
// Each helper logs only suspicious inputs and is rate-limited: the first
// few events per kind are emitted verbatim, then a periodic summary.
// Volume stays low enough to preserve the session marker. No Vulkan
// behavior is changed.
void log_magenta_diag_create_image(
    const VkImageCreateInfo* pCreateInfo,
    bool is_virtualized_replacement,
    bool is_native_buffer_path);

void log_magenta_diag_create_image_view(
    VkImage image,
    const VkImageViewCreateInfo* pCreateInfo,
    VkFormat tracked_image_format,
    VkImageType tracked_image_type,
    VkImageUsageFlags tracked_image_usage,
    bool tracked_is_suspicious);

void log_magenta_diag_copy_image_route(
    const char* api_name,
    const CopyImageRouteInfo& route,
    bool blocked_by_policy);

#include "android_hwvulkan_compat.h"

#include <android/log.h>
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>

#include <cstring>
#include <string>

#define VORTEK_HAL_LOG_TAG "VortekHal"
#define VORTEK_HAL_LOGI(...) __android_log_print(ANDROID_LOG_INFO, VORTEK_HAL_LOG_TAG, __VA_ARGS__)
#define VORTEK_HAL_LOGW(...) __android_log_print(ANDROID_LOG_WARN, VORTEK_HAL_LOG_TAG, __VA_ARGS__)
#define VORTEK_HAL_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, VORTEK_HAL_LOG_TAG, __VA_ARGS__)

extern "C" hwvulkan_module_t HMI;

namespace {

struct BackendState {
    void* handle = nullptr;
    const hwvulkan_module_t* module = nullptr;
    std::string path;
};

struct LayerState {
    void* handle = nullptr;
    PFN_vkCreateInstance create_instance = nullptr;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
    std::string path;
};

struct WrappedVulkanDevice {
    hwvulkan_device_t device{};
    hwvulkan_device_t* backend_device = nullptr;
};

using SetAndroidHalBackendFn = void (*)(
    PFN_vkCreateInstance backend_create_instance,
    PFN_vkGetInstanceProcAddr backend_gipa);

BackendState g_backend;
LayerState g_layer;

std::string dirname_of(const char* path) {
    if (!path) {
        return {};
    }
    const char* slash = std::strrchr(path, '/');
    if (!slash) {
        return {};
    }
    return std::string(path, static_cast<size_t>(slash - path));
}

std::string own_library_dir() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&own_library_dir), &info) == 0 || !info.dli_fname) {
        VORTEK_HAL_LOGW("Could not resolve shim path with dladdr; falling back to backend name lookup");
        return {};
    }
    return dirname_of(info.dli_fname);
}

bool load_backend() {
    if (g_backend.module) {
        return true;
    }

    const std::string shim_dir = own_library_dir();
    g_backend.handle = nullptr;
    if (!shim_dir.empty()) {
        g_backend.path = shim_dir + "/vulkan.samsung.so";
        VORTEK_HAL_LOGI("Loading Samsung Vulkan HAL backend from %s", g_backend.path.c_str());
        g_backend.handle = dlopen(g_backend.path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    if (!g_backend.handle) {
        g_backend.path = "/vendor/lib64/hw/vulkan.samsung.so";
        VORTEK_HAL_LOGI("Falling back to device system backend: %s", g_backend.path.c_str());
        g_backend.handle = dlopen(g_backend.path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    if (!g_backend.handle) {
        g_backend.path = "vulkan.samsung.so";
        VORTEK_HAL_LOGI("Falling back to default search: %s", g_backend.path.c_str());
        g_backend.handle = dlopen(g_backend.path.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    if (!g_backend.handle) {
        VORTEK_HAL_LOGE("dlopen backend failed: %s", dlerror());
        return false;
    }

    dlerror();
    auto* module = reinterpret_cast<const hwvulkan_module_t*>(dlsym(g_backend.handle, "HMI"));
    const char* dlsym_error = dlerror();
    if (dlsym_error || !module) {
        VORTEK_HAL_LOGE("Backend HMI lookup failed: %s", dlsym_error ? dlsym_error : "null symbol");
        return false;
    }

    if (module->common.tag != HARDWARE_MODULE_TAG) {
        VORTEK_HAL_LOGW("Backend HMI tag is 0x%x, expected 0x%x", module->common.tag, HARDWARE_MODULE_TAG);
    }
    if (!module->common.methods || !module->common.methods->open) {
        VORTEK_HAL_LOGE("Backend HMI has no open method");
        return false;
    }

    g_backend.module = module;
    VORTEK_HAL_LOGI(
        "Backend HMI loaded: id=%s name=%s api=0x%x",
        module->common.id ? module->common.id : "(null)",
        module->common.name ? module->common.name : "(null)",
        module->common.module_api_version);
    return true;
}

bool load_layer(
    PFN_vkCreateInstance backend_create_instance,
    PFN_vkGetInstanceProcAddr backend_gipa) {
    if (g_layer.create_instance && g_layer.get_instance_proc_addr) {
        return true;
    }

    const std::string shim_dir = own_library_dir();
    g_layer.path = shim_dir.empty() ? "libVkLayer_VortekXclipse.so" : shim_dir + "/libVkLayer_VortekXclipse.so";

    VORTEK_HAL_LOGI("Loading Vortek layer from %s", g_layer.path.c_str());
    g_layer.handle = dlopen(g_layer.path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!g_layer.handle) {
        VORTEK_HAL_LOGE("dlopen layer failed: %s", dlerror());
        return false;
    }

    dlerror();
    auto set_backend = reinterpret_cast<SetAndroidHalBackendFn>(
        dlsym(g_layer.handle, "VortekXclipse_SetAndroidHalBackend"));
    const char* set_backend_error = dlerror();
    if (set_backend_error || !set_backend) {
        VORTEK_HAL_LOGE("Layer backend injection symbol lookup failed: %s", set_backend_error ? set_backend_error : "null symbol");
        return false;
    }

    dlerror();
    g_layer.create_instance = reinterpret_cast<PFN_vkCreateInstance>(
        dlsym(g_layer.handle, "vkCreateInstance"));
    const char* create_instance_error = dlerror();
    if (create_instance_error || !g_layer.create_instance) {
        VORTEK_HAL_LOGE("Layer vkCreateInstance lookup failed: %s", create_instance_error ? create_instance_error : "null symbol");
        return false;
    }

    dlerror();
    g_layer.get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(g_layer.handle, "vkGetInstanceProcAddr"));
    const char* gipa_error = dlerror();
    if (gipa_error || !g_layer.get_instance_proc_addr) {
        VORTEK_HAL_LOGE("Layer vkGetInstanceProcAddr lookup failed: %s", gipa_error ? gipa_error : "null symbol");
        return false;
    }

    set_backend(backend_create_instance, backend_gipa);
    VORTEK_HAL_LOGI(
        "Vortek layer loaded and backend injected: layer_create_instance=%p layer_gipa=%p backend_create_instance=%p backend_gipa=%p",
        reinterpret_cast<void*>(g_layer.create_instance),
        reinterpret_cast<void*>(g_layer.get_instance_proc_addr),
        reinterpret_cast<void*>(backend_create_instance),
        reinterpret_cast<void*>(backend_gipa));
    return true;
}

int wrapped_close(hw_device_t* device) {
    auto* wrapped = reinterpret_cast<WrappedVulkanDevice*>(device);
    if (!wrapped) {
        return 0;
    }

    int result = 0;
    if (wrapped->backend_device && wrapped->backend_device->common.close) {
        result = wrapped->backend_device->common.close(&wrapped->backend_device->common);
        VORTEK_HAL_LOGI("backend close result=%d", result);
    }
    delete wrapped;
    return result;
}

int vortek_open(const hw_module_t* module, const char* id, hw_device_t** device) {
    (void)module;
    VORTEK_HAL_LOGI("open requested: id=%s", id ? id : "(null)");

    if (!device) {
        VORTEK_HAL_LOGE("open failed: null device output pointer");
        return -EINVAL;
    }
    *device = nullptr;

    if (!id || std::strcmp(id, HWVULKAN_DEVICE_0) != 0) {
        VORTEK_HAL_LOGE("open failed: unsupported device id %s", id ? id : "(null)");
        return -EINVAL;
    }

    if (!load_backend()) {
        return -EINVAL;
    }

    hw_device_t* backend_hw_device = nullptr;
    int result = g_backend.module->common.methods->open(&g_backend.module->common, id, &backend_hw_device);
    VORTEK_HAL_LOGI("backend open result=%d device=%p", result, backend_hw_device);
    if (result != 0 || !backend_hw_device) {
        return result != 0 ? result : -EINVAL;
    }

    auto* backend_device = reinterpret_cast<hwvulkan_device_t*>(backend_hw_device);
    if (!backend_device->CreateInstance || !backend_device->GetInstanceProcAddr) {
        VORTEK_HAL_LOGE(
            "backend device missing required entrypoints: CreateInstance=%p GetInstanceProcAddr=%p",
            reinterpret_cast<void*>(backend_device->CreateInstance),
            reinterpret_cast<void*>(backend_device->GetInstanceProcAddr));
        if (backend_device->common.close) {
            backend_device->common.close(&backend_device->common);
        }
        return -EINVAL;
    }

    if (!load_layer(backend_device->CreateInstance, backend_device->GetInstanceProcAddr)) {
        if (backend_device->common.close) {
            backend_device->common.close(&backend_device->common);
        }
        return -EINVAL;
    }

    auto* wrapped = new WrappedVulkanDevice();
    wrapped->backend_device = backend_device;
    wrapped->device.common = backend_device->common;
    wrapped->device.common.module = const_cast<hw_module_t*>(&HMI.common);
    wrapped->device.common.close = wrapped_close;
    wrapped->device.CreateInstance = g_layer.create_instance;
    wrapped->device.GetInstanceProcAddr = g_layer.get_instance_proc_addr;
    wrapped->device.EnumerateInstanceExtensionProperties =
        backend_device->EnumerateInstanceExtensionProperties;

    *device = &wrapped->device.common;
    VORTEK_HAL_LOGI(
        "returning wrapped device=%p backend=%p layer_CreateInstance=%p layer_GIPA=%p",
        *device,
        backend_device,
        reinterpret_cast<void*>(wrapped->device.CreateInstance),
        reinterpret_cast<void*>(wrapped->device.GetInstanceProcAddr));
    return result;
}

hw_module_methods_t g_methods = {
    .open = vortek_open,
};

} // namespace

extern "C" __attribute__((visibility("default"))) hwvulkan_module_t HMI = {
    .common = {
        .tag = HARDWARE_MODULE_TAG,
        .module_api_version = HWVULKAN_MODULE_API_VERSION_0_1,
        .hal_api_version = HARDWARE_HAL_API_VERSION,
        .id = HWVULKAN_HARDWARE_MODULE_ID,
        .name = "Vortek Xclipse Android Vulkan HAL shim",
        .author = "Vortek / ExynosTools",
        .methods = &g_methods,
        .dso = nullptr,
        .reserved = {},
    },
};

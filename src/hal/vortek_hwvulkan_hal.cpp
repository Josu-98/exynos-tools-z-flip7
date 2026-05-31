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

namespace {

struct BackendState {
    void* handle = nullptr;
    const hwvulkan_module_t* module = nullptr;
    std::string path;
};

BackendState g_backend;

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
    g_backend.path = shim_dir.empty() ? "vulkan.samsung.so" : shim_dir + "/vulkan.samsung.so";

    VORTEK_HAL_LOGI("Loading Samsung Vulkan HAL backend from %s", g_backend.path.c_str());
    g_backend.handle = dlopen(g_backend.path.c_str(), RTLD_NOW | RTLD_LOCAL);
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

    int result = g_backend.module->common.methods->open(&g_backend.module->common, id, device);
    VORTEK_HAL_LOGI("backend open result=%d device=%p", result, device ? *device : nullptr);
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


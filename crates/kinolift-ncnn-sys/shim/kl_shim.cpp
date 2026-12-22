// Kinolift C shim over ncnn's C++ API. See kl_shim.h for the contract of every function.
//
// Copyright Kinolift contributors. SPDX-License-Identifier: Apache-2.0
//
// Verified against the headers of ncnn 20261020 (commit 7e36d25cb153092ba87a60530455c7376fedf452)
// with Kinolift's patches (tools/ncnn/patches): gpu.h (create_gpu_instance, get_gpu_count,
// GpuInfo, VulkanDevice::get_heap_budget), net.h (Net::load_param_mem,
// Net::load_model(const DataReader&), Extractor::input/extract by index), datareader.h
// (DataReader::read), option.h (Option::vulkan_pending_dispatch_threshold), platform.h
// (ncnn::set_log_sink) and c_api.cpp (ncnn_net_t is a struct whose pthis is a Net*,
// ncnn_extractor_t is an Extractor*, ncnn_mat_t is a Mat*).

#include "kl_shim.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "ncnn/datareader.h"
#include "ncnn/mat.h"
#include "ncnn/net.h"
#include "ncnn/option.h"
#include "ncnn/platform.h"

#if NCNN_VULKAN
#include "ncnn/gpu.h"
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

// The options and hooks below exist only in an ncnn built with Kinolift's patches. Without them
// the shim would not compile anyway; this says why, and what to do.
#if !defined(KINOLIFT_NCNN_PATCH_0001) || !defined(KINOLIFT_NCNN_PATCH_0002)
#error "ncnn was built without Kinolift's patches (tools/ncnn/patches): rebuild it with tools/ncnn/build.sh (tools/ncnn/build.ps1 on Windows)"
#endif
#if NCNN_VULKAN && !defined(KINOLIFT_NCNN_PATCH_0003)
#error "ncnn was built without Kinolift's patch 0003 (tools/ncnn/patches): rebuild it with tools/ncnn/build.sh (tools/ncnn/build.ps1 on Windows)"
#endif
#if NCNN_STDIO && !defined(__ANDROID__) && !defined(KINOLIFT_NCNN_PATCH_0004)
#error "ncnn was built without Kinolift's patch 0004 (tools/ncnn/patches): rebuild it with tools/ncnn/build.sh (tools/ncnn/build.ps1 on Windows)"
#endif

#if NCNN_VULKAN && NCNN_SIMPLEVK && defined(__APPLE__)
// ---------------------------------------------------------------------------------------------
// Apple: definition for simplevk's weak_import reference to the global `vkGetInstanceProcAddr`.
//
// ncnn's simplevk.cpp declares `extern "C" vkGetInstanceProcAddr(...) __attribute__((weak_import))`
// on Apple as a last-resort "statically linked MoltenVK" loader, and ncnn's CMake satisfies it
// with `-Wl,-weak_library,simplevk.tbd`, a stub for `@rpath/libvulkan.dylib`. Cargo cannot pass
// that flag to downstream links, and linking the stub as a plain library makes ld64 record a
// *strong* `@rpath/libvulkan.dylib` dependency in every binary where the GPU code is dead-stripped
// (verified: such binaries fail to launch with "Library not loaded: @rpath/libvulkan.dylib").
//
// Defining the symbol here resolves the reference at static-link time, so no binary depends on
// any Vulkan library; the driver is always dlopen'ed (explicit path, VK_ICD_FILENAMES, the system
// loader or MoltenVK at their Homebrew and Vulkan SDK paths). The definition is weak, so an
// application that really links MoltenVK statically still wins. It is only reached after every
// dlopen attempt has failed (never for an explicit driver path: Kinolift's patch 0003 tries only
// that one), and then reports "no driver" through the Vulkan entry points ncnn calls next, whose
// VkResult ncnn checks (create_gpu_instance fails cleanly with "vkEnumerateInstanceExtensionProperties
// failed -3").
// ---------------------------------------------------------------------------------------------
namespace {

VKAPI_ATTR VkResult VKAPI_CALL kl_no_driver_enumerate_instance_extensions(const char*, uint32_t* count, VkExtensionProperties*)
{
    if (count)
        *count = 0;
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL kl_no_driver_enumerate_instance_layers(uint32_t* count, VkLayerProperties*)
{
    if (count)
        *count = 0;
    return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL kl_no_driver_create_instance(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance* instance)
{
    if (instance)
        *instance = 0;
    return VK_ERROR_INITIALIZATION_FAILED;
}

} // namespace

extern "C" __attribute__((weak)) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char* name)
{
    if (instance || !name)
        return nullptr;
    if (std::strcmp(name, "vkEnumerateInstanceExtensionProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&kl_no_driver_enumerate_instance_extensions);
    if (std::strcmp(name, "vkEnumerateInstanceLayerProperties") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&kl_no_driver_enumerate_instance_layers);
    if (std::strcmp(name, "vkCreateInstance") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&kl_no_driver_create_instance);
    return nullptr;
}
#endif // NCNN_VULKAN && NCNN_SIMPLEVK && __APPLE__

namespace {

ncnn::Net* as_net(ncnn_net_t net)
{
    return net ? static_cast<ncnn::Net*>(net->pthis) : nullptr;
}

// Copy a C string into a fixed buffer, always NUL-terminating.
void copy_name(char* dst, size_t cap, const char* src)
{
    if (cap == 0)
        return;
    if (!src)
    {
        dst[0] = '\0';
        return;
    }
    size_t n = std::strlen(src);
    if (n >= cap)
        n = cap - 1;
    std::memcpy(dst, src, n);
    dst[n] = '\0';
}

// A DataReader over [data, data + len) that never reads past the end. It deliberately does not
// implement reference(): ncnn then copies the weights, so the loaded net does not borrow the
// caller's buffer after kl_net_load_model_memory returns.
class BoundedDataReader : public ncnn::DataReader
{
public:
    BoundedDataReader(const unsigned char* data, size_t len)
        : data_(data), len_(len), pos_(0)
    {
    }

    size_t read(void* buf, size_t size) const override
    {
        size_t remaining = len_ - pos_;
        size_t n = size < remaining ? size : remaining;
        if (n > 0)
        {
            std::memcpy(buf, data_ + pos_, n);
            pos_ += n;
        }
        return n;
    }

    size_t consumed() const
    {
        return pos_;
    }

private:
    const unsigned char* data_;
    size_t len_;
    mutable size_t pos_;
};

// Copy a message into error[0..capacity), NUL-terminated and truncated; a no-op without a buffer.
void set_error(char* error, size_t capacity, const char* message)
{
    if (error && capacity > 0)
        copy_name(error, capacity, message);
}

#if NCNN_VULKAN
#if defined(_WIN32)
// FormatMessage's text for a Windows error code, in UTF-8, with the code appended.
std::string windows_error_message(DWORD code)
{
    char code_text[32];
    std::snprintf(code_text, sizeof(code_text), "error %lu", static_cast<unsigned long>(code));

    wchar_t* buffer = 0;
    const DWORD length = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                        0, code, 0, reinterpret_cast<LPWSTR>(&buffer), 0, 0);
    std::string text;
    if (length > 0 && buffer)
    {
        const int size = WideCharToMultiByte(CP_UTF8, 0, buffer, static_cast<int>(length), 0, 0, 0, 0);
        if (size > 0)
        {
            text.resize(static_cast<size_t>(size));
            WideCharToMultiByte(CP_UTF8, 0, buffer, static_cast<int>(length), &text[0], size, 0, 0);
        }
    }
    if (buffer)
        LocalFree(buffer);
    while (!text.empty() && (text[text.size() - 1] == '\n' || text[text.size() - 1] == '\r' || text[text.size() - 1] == ' ' || text[text.size() - 1] == '.'))
        text.erase(text.size() - 1);
    return text.empty() ? std::string(code_text) : text + " (" + code_text + ")";
}
#endif

// One reference to a shared library, released on destruction. Used to check an explicit Vulkan
// driver before ncnn loads it, so that a failure can carry the operating system's reason.
class DriverLibrary
{
public:
    DriverLibrary()
        : handle_(0)
    {
    }

    ~DriverLibrary()
    {
#if defined(_WIN32)
        if (handle_)
            FreeLibrary(handle_);
#else
        if (handle_)
            dlclose(handle_);
#endif
    }

    // Loads the library at utf8_path the way ncnn's simplevk does (Kinolift patch 0003) and
    // checks that it exports a Vulkan entry point. Returns an empty string on success, otherwise
    // why it failed.
    std::string load(const char* utf8_path)
    {
#if defined(_WIN32)
        const int wide_length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path, -1, 0, 0);
        if (wide_length <= 0)
            return "the path is not valid UTF-8";
        std::vector<wchar_t> wide(static_cast<size_t>(wide_length));
        if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path, -1, &wide[0], wide_length) != wide_length)
            return "the path is not valid UTF-8";
        handle_ = LoadLibraryW(&wide[0]);
        if (!handle_)
            return windows_error_message(GetLastError());
#else
        handle_ = dlopen(utf8_path, RTLD_NOW | RTLD_LOCAL);
        if (!handle_)
        {
            const char* reason = dlerror();
            return reason ? reason : "dlopen failed";
        }
#endif
        if (!has_symbol("vk_icdGetInstanceProcAddr") && !has_symbol("vkGetInstanceProcAddr"))
            return "the library is neither a Vulkan loader nor a Vulkan driver (it exports neither vkGetInstanceProcAddr nor vk_icdGetInstanceProcAddr)";
        return std::string();
    }

private:
    DriverLibrary(const DriverLibrary&);
    DriverLibrary& operator=(const DriverLibrary&);

    bool has_symbol(const char* name) const
    {
#if defined(_WIN32)
        return GetProcAddress(handle_, name) != 0;
#else
        return dlsym(handle_, name) != 0;
#endif
    }

#if defined(_WIN32)
    HMODULE handle_;
#else
    void* handle_;
#endif
};
#endif // NCNN_VULKAN

#ifdef KINOLIFT_NCNN_PATCH_0004
// The sink kl_set_log_sink installed. ncnn's log_sink_t has C++ language linkage and
// kl_log_sink_t has C linkage, so ncnn gets forward_log, which calls the current sink, rather
// than a cast between the two function pointer types.
std::atomic<kl_log_sink_t> g_log_sink(nullptr);

void forward_log(int level, const char* message)
{
    kl_log_sink_t sink = g_log_sink.load();
    if (sink)
        sink(level, message);
}
#endif

#if defined(KL_FAULT_INJECTION) && NCNN_VULKAN
// kl_test_fail_device_allocations: a wrapper around ncnn's vkAllocateMemory function pointer.
PFN_vkAllocateMemory g_real_allocate_memory = 0;
std::atomic<uint32_t> g_allocation_calls(0);
std::atomic<uint32_t> g_fail_after(0);
std::atomic<uint32_t> g_fail_count(0);

VKAPI_ATTR VkResult VKAPI_CALL failing_allocate_memory(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator, VkDeviceMemory* memory)
{
    const uint32_t call = g_allocation_calls.fetch_add(1) + 1;
    const uint32_t after = g_fail_after.load();
    if (call > after && call - after <= g_fail_count.load())
    {
        if (memory)
            *memory = 0;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    return g_real_allocate_memory(device, info, allocator, memory);
}

// kl_test_fail_queue_submits: the same for ncnn's vkQueueSubmit function pointer. A failed submit
// returns VK_ERROR_UNKNOWN (Vulkan 1.2; simplevk.h predates it), what a driver that rejects work
// for no stated reason reports.
const VkResult kVkErrorUnknown = static_cast<VkResult>(-13);
PFN_vkQueueSubmit g_real_queue_submit = 0;
std::atomic<uint32_t> g_submit_calls(0);
std::atomic<uint32_t> g_submit_fail_after(0);
std::atomic<uint32_t> g_submit_fail_count(0);

VKAPI_ATTR VkResult VKAPI_CALL failing_queue_submit(VkQueue queue, uint32_t submit_count, const VkSubmitInfo* submits, VkFence fence)
{
    const uint32_t call = g_submit_calls.fetch_add(1) + 1;
    const uint32_t after = g_submit_fail_after.load();
    if (call > after && call - after <= g_submit_fail_count.load())
        return kVkErrorUnknown;
    return g_real_queue_submit(queue, submit_count, submits, fence);
}
#endif

// Run f(), translating any C++ exception into an error code.
template <typename F>
int guarded(F f)
{
    try
    {
        return f();
    }
    catch (const std::bad_alloc&)
    {
        return KL_ERR_OUT_OF_MEMORY;
    }
    catch (...)
    {
        return KL_ERR_EXCEPTION;
    }
}

#if NCNN_VULKAN
// Holds every queue ncnn created on a device, taken from ncnn's own queue pool, and gives them
// back on destruction (also during unwinding).
class AllQueuesHeld
{
public:
    explicit AllQueuesHeld(const ncnn::VulkanDevice* dev)
        : dev_(dev)
    {
    }

    ~AllQueuesHeld()
    {
        for (size_t i = held_.size(); i > 0; i--)
            dev_->reclaim_queue(held_[i - 1].family, held_[i - 1].queue);
    }

    // Take `count` queues of `family`, blocking until other threads release them. Reserves first,
    // so a std::bad_alloc can only happen before a queue is taken.
    bool take(uint32_t family, uint32_t count)
    {
        held_.reserve(held_.size() + count);
        for (uint32_t i = 0; i < count; i++)
        {
            VkQueue queue = dev_->acquire_queue(family);
            if (!queue)
                return false;
            held_.push_back(Held{family, queue});
        }
        return true;
    }

private:
    AllQueuesHeld(const AllQueuesHeld&);
    AllQueuesHeld& operator=(const AllQueuesHeld&);

    struct Held
    {
        uint32_t family;
        VkQueue queue;
    };

    const ncnn::VulkanDevice* dev_;
    std::vector<Held> held_;
};

// Take every queue ncnn created on a device: the compute family first, then the transfer family
// (the order ncnn's VkTransfer uses; see device_wait_idle_synchronized). False if a queue is
// missing.
bool take_all_queues(AllQueuesHeld& queues, const ncnn::GpuInfo& info)
{
    if (!queues.take(info.compute_queue_family_index(), info.compute_queue_count()))
        return false;
    if (info.transfer_queue_family_index() != info.compute_queue_family_index()
            && !queues.take(info.transfer_queue_family_index(), info.transfer_queue_count()))
        return false;
    return true;
}

// One lock per device index (ncnn handles at most 32 devices, gpu.cpp NCNN_MAX_GPU_COUNT) for
// device_wait_idle_synchronized: two probes taking a device's queues at the same time could each
// end up holding some of them and wait for the others forever.
const int kProbeLockCount = 32;
std::mutex g_probe_locks[kProbeLockCount];

// vkDeviceWaitIdle with the external synchronisation the Vulkan spec requires for it ("host
// access to all VkQueue objects created from device must be externally synchronized"). Other
// threads may be running extractions on the same device (a shared Net is the supported pattern),
// and ncnn submits only while holding a queue from VulkanDevice::acquire_queue (command.cpp:
// VkCompute and VkTransfer). Taking every queue from that pool -- compute family first, then the
// transfer family, the order ncnn's VkTransfer uses, so this cannot deadlock with it -- waits for
// in-flight submissions to finish and keeps new ones out until the probe returns. ncnn creates
// queues only from these two families (gpu.cpp, VulkanDevice::VulkanDevice); when they coincide
// the transfer queues are the compute queues. Probes of one device run one at a time (see
// g_probe_locks); ncnn's own submissions take one queue at a time, so they cannot deadlock with
// a probe either.
int device_wait_idle_synchronized(int device_index, const ncnn::VulkanDevice* dev)
{
    std::lock_guard<std::mutex> probe(g_probe_locks[device_index % kProbeLockCount]);
    AllQueuesHeld queues(dev);
    if (!take_all_queues(queues, dev->info))
        return KL_ERR_NO_DEVICE;
    return static_cast<int>(ncnn::vkDeviceWaitIdle(dev->vkdevice()));
}

#if defined(KL_FAULT_INJECTION)
// kl_test_hold_device_queues: the queues a test holds (at most one device's at a time), and the
// device probes that have started and not yet returned.
std::mutex g_test_hold_lock;
AllQueuesHeld* g_test_held = 0;
std::atomic<int> g_probes_in_flight(0);

class ProbeInFlight
{
public:
    ProbeInFlight()
    {
        g_probes_in_flight.fetch_add(1);
    }

    ~ProbeInFlight()
    {
        g_probes_in_flight.fetch_sub(1);
    }

private:
    ProbeInFlight(const ProbeInFlight&);
    ProbeInFlight& operator=(const ProbeInFlight&);
};
#endif // KL_FAULT_INJECTION
#endif // NCNN_VULKAN

} // namespace

extern "C" {

int kl_has_vulkan(void)
{
#if NCNN_VULKAN
    return 1;
#else
    return 0;
#endif
}

int kl_gpu_instance_create(const char* driver_path)
{
#if NCNN_VULKAN
    // ncnn marks the instance as "created" before it tries anything (gpu.cpp,
    // create_gpu_instance), so after any failure -- an error return *or* an exception such as
    // std::bad_alloc from one of its std::vectors -- every later create_gpu_instance() returns -1
    // without trying again, and a half-loaded driver stays dlopen'ed. destroy_gpu_instance()
    // undoes whatever was set up and resets that flag, so the caller may retry (for example with
    // a different driver path). ncnn's instance lock is a RAII guard, so it is already released
    // when an exception reaches us.
    int ret = guarded([&]() -> int { return ncnn::create_gpu_instance(driver_path) == 0 ? KL_OK : KL_ERR_VULKAN_UNAVAILABLE; });
    if (ret != KL_OK)
        kl_gpu_instance_destroy();
    return ret;
#else
    (void)driver_path;
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

int kl_gpu_instance_create_ex(const char* driver_path, char* error, size_t error_capacity)
{
    if (!error && error_capacity > 0)
        return KL_ERR_INVALID_ARGUMENT;
    set_error(error, error_capacity, "");
#if NCNN_VULKAN
    if (!driver_path || driver_path[0] == '\0')
        return kl_gpu_instance_create(nullptr);
    return guarded([&]() -> int {
        // Keep the library loaded until ncnn has loaded it too, so it is not unloaded and loaded
        // again in between.
        DriverLibrary library;
        const std::string reason = library.load(driver_path);
        if (!reason.empty())
        {
            set_error(error, error_capacity, reason.c_str());
            return KL_ERR_DRIVER_LOAD;
        }
        return kl_gpu_instance_create(driver_path);
    });
#else
    (void)driver_path;
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

void kl_gpu_instance_destroy(void)
{
#if NCNN_VULKAN
    try
    {
        ncnn::destroy_gpu_instance();
    }
    catch (...)
    {
        // destroy_gpu_instance only frees memory and destroys Vulkan objects; nothing useful can
        // be done about a throw here, and it must not unwind into the caller.
    }
#endif
}

int kl_gpu_count(void)
{
#if NCNN_VULKAN
    return guarded([]() -> int { return ncnn::get_gpu_count(); });
#else
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

int kl_gpu_default_index(void)
{
#if NCNN_VULKAN
    return guarded([]() -> int {
        if (ncnn::get_gpu_count() <= 0)
            return KL_ERR_NO_DEVICE;
        return ncnn::get_default_gpu_index();
    });
#else
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

int kl_gpu_info_get(int device_index, kl_gpu_info* out)
{
    if (!out)
        return KL_ERR_INVALID_ARGUMENT;
    std::memset(out, 0, sizeof(*out));
#if NCNN_VULKAN
    return guarded([&]() -> int {
        // get_gpu_info() indexes its table without a bounds check, so check here.
        if (device_index < 0 || device_index >= ncnn::get_gpu_count())
            return KL_ERR_INVALID_ARGUMENT;

        const ncnn::GpuInfo& info = ncnn::get_gpu_info(device_index);
        out->device_index = info.device_index();
        out->device_type = info.type();
        out->vendor_id = info.vendor_id();
        out->device_id = info.device_id();
        out->api_version = info.api_version();
        out->driver_version = info.driver_version();
        out->driver_id = info.driver_id();
        out->compute_queue_count = info.compute_queue_count();
        out->subgroup_size = info.subgroup_size();
        out->max_workgroup_invocations = info.max_workgroup_invocations();
        out->rough_score = info.rough_score();

        const VkPhysicalDeviceMemoryProperties& mem = info.physicalDeviceMemoryProperties();
        uint64_t largest = 0;
        for (uint32_t i = 0; i < mem.memoryHeapCount && i < VK_MAX_MEMORY_HEAPS; i++)
        {
            if ((mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && mem.memoryHeaps[i].size > largest)
                largest = mem.memoryHeaps[i].size;
        }
        out->device_local_heap_bytes = largest;

        out->support_memory_budget = info.support_VK_EXT_memory_budget() ? 1 : 0;
        out->support_fp16_packed = info.support_fp16_packed() ? 1 : 0;
        out->support_fp16_storage = info.support_fp16_storage() ? 1 : 0;
        out->support_fp16_arithmetic = info.support_fp16_arithmetic() ? 1 : 0;
        out->support_int8_storage = info.support_int8_storage() ? 1 : 0;
        out->support_int8_arithmetic = info.support_int8_arithmetic() ? 1 : 0;
        out->support_bf16_storage = info.support_bf16_storage() ? 1 : 0;
        out->support_cooperative_matrix = info.support_cooperative_matrix() ? 1 : 0;

        const uint8_t* uuid = info.pipeline_cache_uuid();
        if (uuid)
            std::memcpy(out->pipeline_cache_uuid, uuid, KL_GPU_UUID_SIZE);

        copy_name(out->device_name, KL_GPU_NAME_CAPACITY, info.device_name());
        copy_name(out->driver_name, KL_GPU_NAME_CAPACITY, info.driver_name());
        return KL_OK;
    });
#else
    (void)device_index;
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

int kl_gpu_heap_budget_mb(int device_index, uint32_t* out_mb)
{
    if (!out_mb)
        return KL_ERR_INVALID_ARGUMENT;
    *out_mb = 0;
#if NCNN_VULKAN
    return guarded([&]() -> int {
        if (device_index < 0 || device_index >= ncnn::get_gpu_count())
            return KL_ERR_INVALID_ARGUMENT;
        ncnn::VulkanDevice* dev = ncnn::get_gpu_device(device_index);
        if (!dev || !dev->is_valid())
            return KL_ERR_NO_DEVICE;
        *out_mb = dev->get_heap_budget();
        return KL_OK;
    });
#else
    (void)device_index;
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

int kl_gpu_device_status(int device_index)
{
#if NCNN_VULKAN
#if defined(KL_FAULT_INJECTION)
    ProbeInFlight in_flight;
#endif
    return guarded([&]() -> int {
        if (device_index < 0 || device_index >= ncnn::get_gpu_count())
            return KL_ERR_INVALID_ARGUMENT;
        ncnn::VulkanDevice* dev = ncnn::get_gpu_device(device_index);
        if (!dev || !dev->is_valid())
            return KL_ERR_NO_DEVICE;
        return device_wait_idle_synchronized(device_index, dev);
    });
#else
    (void)device_index;
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

int kl_net_load_param_memory(ncnn_net_t net, const char* text)
{
    ncnn::Net* n = as_net(net);
    if (!n || !text)
        return KL_ERR_INVALID_ARGUMENT;
    return guarded([&]() -> int { return n->load_param_mem(text); });
}

int kl_net_load_param_file(ncnn_net_t net, const char* path)
{
    ncnn::Net* n = as_net(net);
    if (!n || !path)
        return KL_ERR_INVALID_ARGUMENT;
    return guarded([&]() -> int { return n->load_param(path); });
}

int kl_net_load_model_file(ncnn_net_t net, const char* path)
{
    ncnn::Net* n = as_net(net);
    if (!n || !path)
        return KL_ERR_INVALID_ARGUMENT;
    return guarded([&]() -> int { return n->load_model(path); });
}

int kl_net_load_model_memory(ncnn_net_t net, const unsigned char* data, size_t len, size_t* consumed)
{
    if (consumed)
        *consumed = 0;
    ncnn::Net* n = as_net(net);
    if (!n || (!data && len > 0))
        return KL_ERR_INVALID_ARGUMENT;
    BoundedDataReader reader(data, len);
    int ret = guarded([&]() -> int { return n->load_model(reader); });
    if (consumed)
        *consumed = reader.consumed();
    return ret;
}

int kl_net_uses_vulkan(ncnn_net_t net)
{
    ncnn::Net* n = as_net(net);
    if (!n)
        return KL_ERR_INVALID_ARGUMENT;
#if NCNN_VULKAN
    return n->opt.use_vulkan_compute ? 1 : 0;
#else
    return 0;
#endif
}

void kl_option_set_lightmode(ncnn_option_t opt, int enable)
{
    if (opt)
        reinterpret_cast<ncnn::Option*>(opt)->lightmode = enable != 0;
}

int kl_option_get_lightmode(const ncnn_option_t opt)
{
    if (!opt)
        return KL_ERR_INVALID_ARGUMENT;
    return reinterpret_cast<const ncnn::Option*>(opt)->lightmode ? 1 : 0;
}

void kl_option_set_pending_dispatch_threshold(ncnn_option_t opt, uint32_t threshold)
{
    if (opt)
        reinterpret_cast<ncnn::Option*>(opt)->vulkan_pending_dispatch_threshold = threshold;
}

uint32_t kl_option_get_pending_dispatch_threshold(const ncnn_option_t opt)
{
    if (!opt)
        return 0;
    return reinterpret_cast<const ncnn::Option*>(opt)->vulkan_pending_dispatch_threshold;
}

void kl_set_log_sink(kl_log_sink_t sink)
{
#ifdef KINOLIFT_NCNN_PATCH_0004
    g_log_sink.store(sink);
    ncnn::set_log_sink(sink ? &forward_log : nullptr);
#else
    (void)sink;
#endif
}

ncnn_extractor_t kl_extractor_create(ncnn_net_t net)
{
    ncnn::Net* n = as_net(net);
    if (!n)
        return nullptr;
    try
    {
        return reinterpret_cast<ncnn_extractor_t>(new ncnn::Extractor(n->create_extractor()));
    }
    catch (...)
    {
        return nullptr;
    }
}

ncnn_mat_t kl_mat_create_3d(int w, int h, int c)
{
    if (w <= 0 || h <= 0 || c <= 0)
        return nullptr;
    try
    {
        ncnn::Mat* m = new ncnn::Mat(w, h, c, static_cast<size_t>(4u), static_cast<ncnn::Allocator*>(nullptr));
        if (m->empty())
        {
            // fastMalloc returned NULL: report the failure instead of handing out an empty mat.
            delete m;
            return nullptr;
        }
        return reinterpret_cast<ncnn_mat_t>(m);
    }
    catch (...)
    {
        return nullptr;
    }
}

int kl_extractor_input(ncnn_extractor_t ex, int blob_index, ncnn_mat_t mat)
{
    if (!ex || !mat)
        return KL_ERR_INVALID_ARGUMENT;
    ncnn::Extractor* e = reinterpret_cast<ncnn::Extractor*>(ex);
    const ncnn::Mat* m = reinterpret_cast<const ncnn::Mat*>(mat);
    return guarded([&]() -> int { return e->input(blob_index, *m); });
}

int kl_extractor_extract(ncnn_extractor_t ex, int blob_index, ncnn_mat_t* out)
{
    if (!out)
        return KL_ERR_INVALID_ARGUMENT;
    *out = nullptr;
    if (!ex)
        return KL_ERR_INVALID_ARGUMENT;
    ncnn::Extractor* e = reinterpret_cast<ncnn::Extractor*>(ex);
    return guarded([&]() -> int {
        ncnn::Mat result;
        // type 0: ncnn converts the blob to fp32, elempack 1, on the CPU before returning it.
        int ret = e->extract(blob_index, result, 0);
        if (ret != 0)
            return ret;
        if (result.empty())
            return -100;
        // ncnn hands out its own blob when no conversion was needed: the extractor keeps a
        // reference to it, the outputs of a Split layer share one buffer, and the input blob is
        // the caller's input mat. The caller writes to what it gets, so it gets storage of its
        // own: a copy unless this reference is the only one.
        if (!result.refcount || NCNN_XADD(result.refcount, 0) != 1)
        {
            ncnn::Mat copy = result.clone();
            if (copy.empty())
                return -100;
            result = copy;
        }
        *out = reinterpret_cast<ncnn_mat_t>(new ncnn::Mat(result));
        return 0;
    });
}

#if defined(KL_FAULT_INJECTION)
int kl_test_fail_device_allocations(uint32_t skip, uint32_t count)
{
#if NCNN_VULKAN
    if (!ncnn::vkAllocateMemory)
        return KL_ERR_VULKAN_UNAVAILABLE;
    // create_gpu_instance loads the function pointers again, so the real function is whatever
    // is installed unless it is the wrapper itself.
    if (ncnn::vkAllocateMemory != &failing_allocate_memory)
        g_real_allocate_memory = ncnn::vkAllocateMemory;
    g_fail_count.store(0);
    g_allocation_calls.store(0);
    g_fail_after.store(skip);
    g_fail_count.store(count);
    ncnn::vkAllocateMemory = &failing_allocate_memory;
    return KL_OK;
#else
    (void)skip;
    (void)count;
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

uint32_t kl_test_device_allocation_count(void)
{
#if NCNN_VULKAN
    return g_allocation_calls.load();
#else
    return 0;
#endif
}

int kl_test_fail_queue_submits(uint32_t skip, uint32_t count)
{
#if NCNN_VULKAN
    if (!ncnn::vkQueueSubmit)
        return KL_ERR_VULKAN_UNAVAILABLE;
    // As for allocations: create_gpu_instance reloads the pointer, so keep whatever is installed
    // unless it is the wrapper itself.
    if (ncnn::vkQueueSubmit != &failing_queue_submit)
        g_real_queue_submit = ncnn::vkQueueSubmit;
    g_submit_fail_count.store(0);
    g_submit_calls.store(0);
    g_submit_fail_after.store(skip);
    g_submit_fail_count.store(count);
    ncnn::vkQueueSubmit = &failing_queue_submit;
    return KL_OK;
#else
    (void)skip;
    (void)count;
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

uint32_t kl_test_queue_submit_count(void)
{
#if NCNN_VULKAN
    return g_submit_calls.load();
#else
    return 0;
#endif
}

int kl_test_hold_device_queues(int device_index)
{
#if NCNN_VULKAN
    return guarded([&]() -> int {
        if (device_index < 0 || device_index >= ncnn::get_gpu_count())
            return KL_ERR_INVALID_ARGUMENT;
        ncnn::VulkanDevice* dev = ncnn::get_gpu_device(device_index);
        if (!dev || !dev->is_valid())
            return KL_ERR_NO_DEVICE;
        std::lock_guard<std::mutex> lock(g_test_hold_lock);
        if (g_test_held)
            return KL_ERR_INVALID_ARGUMENT;
        std::unique_ptr<AllQueuesHeld> held(new AllQueuesHeld(dev));
        if (!take_all_queues(*held, dev->info))
            return KL_ERR_NO_DEVICE;
        g_test_held = held.release();
        return KL_OK;
    });
#else
    (void)device_index;
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

int kl_test_release_device_queues(void)
{
#if NCNN_VULKAN
    std::lock_guard<std::mutex> lock(g_test_hold_lock);
    // Destroying the holder gives every queue back to ncnn's pool and wakes its waiters.
    delete g_test_held;
    g_test_held = 0;
    return KL_OK;
#else
    return KL_ERR_NOT_BUILT_WITH_VULKAN;
#endif
}

int kl_test_device_probes_in_flight(void)
{
#if NCNN_VULKAN
    return g_probes_in_flight.load();
#else
    return 0;
#endif
}
#endif // KL_FAULT_INJECTION

} // extern "C"

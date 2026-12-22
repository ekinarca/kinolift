/* Kinolift C shim over the parts of ncnn that its C API (c_api.h) does not expose.
 *
 * Copyright Kinolift contributors. SPDX-License-Identifier: Apache-2.0
 *
 * Why this exists (checked against ncnn 20261020, commit 7e36d25):
 *   - c_api.h has no gpu instance lifecycle (create_gpu_instance / destroy_gpu_instance), no GPU
 *     enumeration (get_gpu_count, GpuInfo) and no heap budget (VulkanDevice::get_heap_budget).
 *   - ncnn_net_load_model_memory() takes no length, so a truncated or mismatched weight blob is
 *     read past its end. kl_net_load_model_memory() reads through a bounded DataReader instead.
 *   - Every entry point here catches C++ exceptions (std::bad_alloc on a corrupt param that asks
 *     for billions of layers, for example) and turns them into error codes, so no exception can
 *     unwind into Rust.
 *   - Kinolift's ncnn patches (tools/ncnn/patches) add options and hooks that c_api.h cannot know
 *     about: the pending dispatch threshold, the log sink. The shim refuses to compile against
 *     unpatched headers.
 *
 * All functions are safe to call from C. Pointers must be valid as documented per function.
 */

#ifndef KINOLIFT_KL_SHIM_H
#define KINOLIFT_KL_SHIM_H

#include <stddef.h>
#include <stdint.h>

#include "ncnn/c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Error codes returned by kl_* functions. ncnn's own codes (0, -1, -100) pass through unchanged
 * where a function forwards an ncnn result; these values are chosen far outside ncnn's range. */
#define KL_OK 0
#define KL_ERR_INVALID_ARGUMENT (-1001)
#define KL_ERR_EXCEPTION (-1002)
#define KL_ERR_OUT_OF_MEMORY (-1003)
#define KL_ERR_NO_DEVICE (-1004)
#define KL_ERR_VULKAN_UNAVAILABLE (-1005)
#define KL_ERR_NOT_BUILT_WITH_VULKAN (-1006)
#define KL_ERR_DRIVER_LOAD (-1007)

#define KL_GPU_NAME_CAPACITY 256
#define KL_GPU_UUID_SIZE 16

/* Static description of one Vulkan physical device, copied out of ncnn::GpuInfo. */
typedef struct kl_gpu_info
{
    int32_t device_index;
    /* VkPhysicalDeviceType mapped by ncnn: 0 discrete, 1 integrated, 2 virtual, 3 cpu. */
    int32_t device_type;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t api_version;
    uint32_t driver_version;
    /* VkDriverId when VK_KHR_driver_properties is available, else 0. */
    uint32_t driver_id;
    uint32_t compute_queue_count;
    uint32_t subgroup_size;
    uint32_t max_workgroup_invocations;
    /* ncnn's rough performance score: above 75 is high end, below 10 low end. */
    uint32_t rough_score;
    /* Size of the largest DEVICE_LOCAL memory heap, in bytes. */
    uint64_t device_local_heap_bytes;
    int32_t support_memory_budget;
    int32_t support_fp16_packed;
    int32_t support_fp16_storage;
    int32_t support_fp16_arithmetic;
    int32_t support_int8_storage;
    int32_t support_int8_arithmetic;
    int32_t support_bf16_storage;
    int32_t support_cooperative_matrix;
    uint8_t pipeline_cache_uuid[KL_GPU_UUID_SIZE];
    /* NUL-terminated, truncated to fit. */
    char device_name[KL_GPU_NAME_CAPACITY];
    char driver_name[KL_GPU_NAME_CAPACITY];
} kl_gpu_info;

/* 1 if this ncnn build has Vulkan compiled in, else 0. */
int kl_has_vulkan(void);

/* Load the Vulkan driver and create ncnn's process-wide VkInstance.
 * driver_path: NULL (or "") lets ncnn search, as Kinolift's patch 0003 leaves the search: the
 * driver VK_ICD_FILENAMES / VK_DRIVER_FILES or NCNN_VULKAN_DRIVER names, and when that fails, the
 * system loader, then well-known drivers (on Apple only at absolute paths where a file exists),
 * then momoten (not on Apple). Otherwise only that library (UTF-8, also on Windows) is tried: when
 * it fails to load, nothing else is.
 * Returns KL_OK, KL_ERR_VULKAN_UNAVAILABLE, KL_ERR_OUT_OF_MEMORY or KL_ERR_EXCEPTION. A failed
 * attempt (error return or exception) is fully undone, so the call can be retried (for example
 * with another driver path). */
int kl_gpu_instance_create(const char* driver_path);

/* kl_gpu_instance_create, but an explicit driver_path is first loaded by the shim itself, so a
 * library that cannot be loaded, or that exports neither vk_icdGetInstanceProcAddr nor
 * vkGetInstanceProcAddr, fails with KL_ERR_DRIVER_LOAD and the operating system's reason
 * (dlerror, or the Windows error message) in error[0..error_capacity), NUL-terminated and
 * truncated to fit. error may be NULL when error_capacity is 0. With a NULL driver_path this is
 * kl_gpu_instance_create(NULL). */
int kl_gpu_instance_create_ex(const char* driver_path, char* error, size_t error_capacity);

/* Destroy ncnn's VkInstance and every VulkanDevice it created. No net or mat that uses a GPU may
 * be alive when this is called. Idempotent. */
void kl_gpu_instance_destroy(void);

/* Number of Vulkan devices ncnn found, or a negative KL_ERR_* code. Requires an instance. */
int kl_gpu_count(void);

/* ncnn's preferred device (discrete first, then integrated, then any), or a negative code. */
int kl_gpu_default_index(void);

/* Copy device_index's description into *out. Returns KL_OK or KL_ERR_INVALID_ARGUMENT. */
int kl_gpu_info_get(int device_index, kl_gpu_info* out);

/* ncnn's current heap budget for device_index in MB: heapBudget from VK_EXT_memory_budget when
 * supported, otherwise 70 % (>= 4 GB heaps) or 50 % of the device-local heap. This creates the
 * device's VkDevice if it does not exist yet (ncnn caches it for later nets). */
int kl_gpu_heap_budget_mb(int device_index, uint32_t* out_mb);

/* Probe a device after a failed extraction: takes every queue of the device from ncnn's queue pool
 * (waiting for in-flight submissions of other threads, which the Vulkan spec requires before
 * vkDeviceWaitIdle), runs vkDeviceWaitIdle on ncnn's VkDevice and returns the raw VkResult
 * (0 = VK_SUCCESS, -4 = VK_ERROR_DEVICE_LOST, ...), or a KL_ERR_* code when the device does not
 * exist. Safe to call while other threads run networks on the same device, and from several
 * threads at once (probes of one device run one after another). */
int kl_gpu_device_status(int device_index);

/* Net loading with exception guards. Text param must be NUL-terminated. Return ncnn's code
 * (0 ok, nonzero failure) or a KL_ERR_* code. */
int kl_net_load_param_memory(ncnn_net_t net, const char* text);
int kl_net_load_param_file(ncnn_net_t net, const char* path);
int kl_net_load_model_file(ncnn_net_t net, const char* path);

/* Load weights from data[0..len). Reads never go past len; a short blob makes ncnn fail cleanly.
 * *consumed receives the number of bytes ncnn read (also on failure). */
int kl_net_load_model_memory(ncnn_net_t net, const unsigned char* data, size_t len, size_t* consumed);

/* 1 if the net will run on Vulkan after loading (ncnn silently falls back to CPU when the chosen
 * device is not usable), 0 if it runs on CPU, negative on error. */
int kl_net_uses_vulkan(ncnn_net_t net);

/* ncnn::Option::lightmode, which c_api.h has no accessor for (ncnn_option_t is an ncnn::Option*). */
void kl_option_set_lightmode(ncnn_option_t opt, int enable);
int kl_option_get_lightmode(const ncnn_option_t opt);

/* ncnn::Option::vulkan_pending_dispatch_threshold (Kinolift patch 0001): submit and wait for the
 * recorded GPU work once more than this many workgroups are pending during a forward pass.
 * 0 (the default) keeps ncnn's choice from the device's rough score (32K to 8M). */
void kl_option_set_pending_dispatch_threshold(ncnn_option_t opt, uint32_t threshold);
uint32_t kl_option_get_pending_dispatch_threshold(const ncnn_option_t opt);

/* Where ncnn's messages go (Kinolift patch 0004). level is 0 for errors and warnings, 1 for
 * information such as the Vulkan device table; message is NUL-terminated, without a trailing
 * newline, at most 1023 bytes (longer messages are cut), and only valid during the call. The sink
 * may be called from any thread, concurrently, and must not throw. NULL restores ncnn's default:
 * errors to stderr, information dropped. Builds without NCNN_STDIO, and Android (where ncnn logs
 * to logcat), ignore the call. */
typedef void (*kl_log_sink_t)(int level, const char* message);
void kl_set_log_sink(kl_log_sink_t sink);

/* Guarded extractor / mat helpers. NULL on failure. */
ncnn_extractor_t kl_extractor_create(ncnn_net_t net);
/* Allocates a w*h*c fp32 mat with elempack 1. NULL when allocation fails (never a mat without
 * storage). */
ncnn_mat_t kl_mat_create_3d(int w, int h, int c);

/* Input / extract by blob index with exception guards. On success *out receives a new mat the
 * caller must ncnn_mat_destroy(); on failure *out is set to NULL. The extracted mat is fp32 with
 * elempack 1 and owns its storage alone: it shares memory with no other mat (not the extractor's
 * blobs, not another extracted output, not the input), so the caller may write to it. An
 * extraction that succeeds without data fails with -100 instead. */
int kl_extractor_input(ncnn_extractor_t ex, int blob_index, ncnn_mat_t mat);
int kl_extractor_extract(ncnn_extractor_t ex, int blob_index, ncnn_mat_t* out);

#ifdef KL_FAULT_INJECTION
/* Test hook, compiled only with the fault-injection feature of kinolift-ncnn-sys: from now on, the
 * device memory allocations (vkAllocateMemory calls, from any thread and device, counted from 1)
 * numbered skip + 1 to skip + count fail with VK_ERROR_OUT_OF_DEVICE_MEMORY; the others reach the
 * driver. count 0 lets every call through but still counts them. Needs a GPU instance, and lasts
 * until it is destroyed. Not thread-safe against concurrent Vulkan work while it is called.
 * Returns KL_OK or KL_ERR_VULKAN_UNAVAILABLE. */
int kl_test_fail_device_allocations(uint32_t skip, uint32_t count);
/* vkAllocateMemory calls seen since the last kl_test_fail_device_allocations. */
uint32_t kl_test_device_allocation_count(void);
/* The same for queue submissions: from now on, the vkQueueSubmit calls numbered skip + 1 to
 * skip + count (from any thread and device, counted from 1) fail with VK_ERROR_UNKNOWN, as from a
 * driver that rejects work. count 0 lets every call through but still counts them. Same
 * conditions as kl_test_fail_device_allocations. */
int kl_test_fail_queue_submits(uint32_t skip, uint32_t count);
/* vkQueueSubmit calls seen since the last kl_test_fail_queue_submits. */
uint32_t kl_test_queue_submit_count(void);
/* Take every queue of a device from ncnn's queue pool, as in-flight GPU work would, and keep them
 * until kl_test_release_device_queues: until then, work on that device and kl_gpu_device_status
 * for it wait. One device at a time. Returns KL_OK, KL_ERR_INVALID_ARGUMENT (bad index, or queues
 * already held) or KL_ERR_NO_DEVICE. Release before the GPU instance is destroyed. */
int kl_test_hold_device_queues(int device_index);
/* Give the held queues back (a no-op if none are held). Returns KL_OK. */
int kl_test_release_device_queues(void);
/* kl_gpu_device_status calls that have started and not yet returned, on any device. */
int kl_test_device_probes_in_flight(void);
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KINOLIFT_KL_SHIM_H */

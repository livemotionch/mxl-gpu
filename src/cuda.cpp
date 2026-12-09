// SPDX-License-Identifier: MIT
// CUDA VMM helpers. libcuda.so.1 is loaded at run time, so libmxl-gpu loads
// on hosts without a GPU and in Vulkan-only processes.
#include "internal.hpp"

#include <cuda.h>
#include <dlfcn.h>

#include <mutex>
#include <algorithm>
#include <iterator>
#include <map>

using namespace mxlgpu;

#define MXG_XSTR(x) MXG_STR(x)
#define MXG_STR(x) #x
#define MXG_CU_FUNCS(X)                 \
    X(cuInit)                           \
    X(cuDeviceGet)                      \
    X(cuDeviceGetCount)                 \
    X(cuDeviceGetUuid_v2)               \
    X(cuDevicePrimaryCtxRetain)         \
    X(cuCtxGetCurrent)                  \
    X(cuCtxSetCurrent)                  \
    X(cuMemCreate)                      \
    X(cuMemRelease)                     \
    X(cuMemExportToShareableHandle)     \
    X(cuMemImportFromShareableHandle)   \
    X(cuMemAddressReserve)              \
    X(cuMemAddressFree)                 \
    X(cuMemMap)                         \
    X(cuMemUnmap)                       \
    X(cuMemSetAccess)                   \
    X(cuMemGetAllocationGranularity)    \
    X(cuDevicePrimaryCtxSetFlags)       \
    X(cuDeviceGetAttribute)             \
    X(cuMemHostRegister)                \
    X(cuMemHostUnregister)              \
    X(cuStreamCreate)                   \
    X(cuStreamDestroy)                  \
    X(cuStreamSynchronize)              \
    X(cuMemcpyHtoDAsync)

namespace
{
    struct Cu
    {
#define MXG_DECL(n) decltype(&n) n##_ = nullptr;
        MXG_CU_FUNCS(MXG_DECL)
#undef MXG_DECL
        bool ok = false;

        Cu()
        {
            void* lib = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
            if (!lib)
            {
                return;
            }
#define MXG_LOAD(n)                                                         \
    n##_ = reinterpret_cast<decltype(n##_)>(::dlsym(lib, MXG_XSTR(n)));     \
    if (!n##_)                                                              \
    {                                                                       \
        return;                                                             \
    }
            MXG_CU_FUNCS(MXG_LOAD)
#undef MXG_LOAD
            ok = cuInit_(0) == CUDA_SUCCESS;
        }
    };

    Cu& cu()
    {
        static Cu c;
        return c;
    }

    // Makes the device's primary context current on this thread unless a
    // context is already current (a CUDA runtime app's own primary context).
    bool bindDevice(int ordinal)
    {
        CUcontext cur = nullptr;
        if (cu().cuCtxGetCurrent_(&cur) == CUDA_SUCCESS && cur)
        {
            return true;
        }
        CUdevice dev{};
        CUcontext ctx{};
        if (cu().cuDeviceGet_(&dev, ordinal) == CUDA_SUCCESS)
        {
            // Block on GPU work instead of spinning (only takes effect before the
            // primary context exists; fails harmlessly afterwards).
            cu().cuDevicePrimaryCtxSetFlags_(dev, CU_CTX_SCHED_BLOCKING_SYNC);
        }
        return cu().cuDeviceGet_(&dev, ordinal) == CUDA_SUCCESS && cu().cuDevicePrimaryCtxRetain_(&ctx, dev) == CUDA_SUCCESS &&
               cu().cuCtxSetCurrent_(ctx) == CUDA_SUCCESS;
    }

    CUmemAllocationProp propFor(int ordinal)
    {
        CUmemAllocationProp p{};
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        p.location.id = ordinal;
        p.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
        return p;
    }

    CUresult mapRW(int ordinal, CUmemGenericAllocationHandle h, size_t size, CUdeviceptr& va)
    {
        CUresult r = cu().cuMemAddressReserve_(&va, size, 0, 0, 0);
        if (r != CUDA_SUCCESS)
        {
            return r;
        }
        if ((r = cu().cuMemMap_(va, size, 0, h, 0)) != CUDA_SUCCESS)
        {
            cu().cuMemAddressFree_(va, size);
            return r;
        }
        CUmemAccessDesc ad{};
        ad.location = propFor(ordinal).location;
        ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if ((r = cu().cuMemSetAccess_(va, size, &ad, 1)) != CUDA_SUCCESS)
        {
            cu().cuMemUnmap_(va, size);
            cu().cuMemAddressFree_(va, size);
        }
        return r;
    }
}

struct mxlGpuCudaMemory_t
{
    CUmemGenericAllocationHandle handle = 0;
    CUdeviceptr va = 0;
    size_t size = 0;
};

extern "C" mxlGpuStatus mxlGpuCudaUuid(int ordinal, uint8_t uuid[16])
{
    if (!cu().ok)
    {
        return MXL_GPU_ERR_NO_CUDA;
    }
    CUdevice dev{};
    CUuuid u{};
    if (cu().cuDeviceGet_(&dev, ordinal) != CUDA_SUCCESS || cu().cuDeviceGetUuid_v2_(&u, dev) != CUDA_SUCCESS)
    {
        return MXL_GPU_ERR_NO_CUDA;
    }
    std::memcpy(uuid, u.bytes, 16);
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuCudaOrdinal(uint8_t const uuid[16], int* ordinal)
{
    if (!cu().ok)
    {
        return MXL_GPU_ERR_NO_CUDA;
    }
    int n = 0;
    cu().cuDeviceGetCount_(&n);
    for (int i = 0; i < n; ++i)
    {
        uint8_t u[16];
        if (mxlGpuCudaUuid(i, u) == MXL_GPU_OK && std::memcmp(u, uuid, 16) == 0)
        {
            *ordinal = i;
            return MXL_GPU_OK;
        }
    }
    return MXL_GPU_ERR_OTHER_GPU;
}

extern "C" mxlGpuStatus mxlGpuCudaAllocate(int ordinal, uint64_t grainSize, uint32_t slotCount, mxlGpuWriterConfig* cfg, uint64_t* devicePtr,
    mxlGpuCudaMemory* memory)
{
    if (!cfg || !memory || grainSize == 0 || slotCount == 0 || slotCount > MAX_SLOTS)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    if (!cu().ok || !bindDevice(ordinal))
    {
        return MXL_GPU_ERR_NO_CUDA;
    }
    auto prop = propFor(ordinal);
    size_t gran = 0;
    if (cu().cuMemGetAllocationGranularity_(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || gran == 0)
    {
        return MXL_GPU_ERR_NO_CUDA;
    }
    uint64_t stride = (grainSize + 4095) & ~uint64_t{4095};
    size_t size = (stride * slotCount + gran - 1) / gran * gran;
    auto* m = new mxlGpuCudaMemory_t;
    m->size = size;
    int fd = -1;
    if (cu().cuMemCreate_(&m->handle, size, &prop, 0) != CUDA_SUCCESS)
    {
        delete m;
        return MXL_GPU_ERR_NO_CUDA;
    }
    if (cu().cuMemExportToShareableHandle_(&fd, m->handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) != CUDA_SUCCESS ||
        mapRW(ordinal, m->handle, size, m->va) != CUDA_SUCCESS)
    {
        if (fd >= 0)
        {
            ::close(fd);
        }
        cu().cuMemRelease_(m->handle);
        delete m;
        return MXL_GPU_ERR_NO_CUDA;
    }
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->version = 1;
    cfg->handleType = MXL_GPU_HANDLE_CUDA_VMM_POSIX_FD;
    cfg->fd = fd; // the caller passes it to mxlGpuCreateWriter (which dups it) and closes it
    cfg->slotCount = slotCount;
    cfg->slotStride = stride;
    cfg->grainSize = grainSize;
    cfg->allocSize = size;
    mxlGpuCudaUuid(ordinal, cfg->deviceUuid);
    if (devicePtr)
    {
        *devicePtr = m->va;
    }
    *memory = m;
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuCudaImport(int ordinal, mxlGpuMemory* mem, uint64_t* devicePtr, mxlGpuCudaMemory* imported)
{
    if (!mem || !imported || mem->fd < 0 || mem->handleType != MXL_GPU_HANDLE_CUDA_VMM_POSIX_FD)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    if (!cu().ok || !bindDevice(ordinal))
    {
        ::close(mem->fd);
        mem->fd = -1;
        return MXL_GPU_ERR_NO_CUDA;
    }
    auto* m = new mxlGpuCudaMemory_t;
    m->size = mem->allocSize;
    CUresult r = cu().cuMemImportFromShareableHandle_(&m->handle, reinterpret_cast<void*>(static_cast<uintptr_t>(mem->fd)),
        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    ::close(mem->fd);
    mem->fd = -1;
    if (r != CUDA_SUCCESS)
    {
        delete m;
        return MXL_GPU_ERR_NO_CUDA;
    }
    if (mapRW(ordinal, m->handle, m->size, m->va) != CUDA_SUCCESS)
    {
        cu().cuMemRelease_(m->handle);
        delete m;
        return MXL_GPU_ERR_NO_CUDA;
    }
    if (devicePtr)
    {
        *devicePtr = m->va;
    }
    *imported = m;
    return MXL_GPU_OK;
}

extern "C" void mxlGpuCudaFree(mxlGpuCudaMemory m)
{
    if (!m || !cu().ok)
    {
        return;
    }
    if (m->va)
    {
        cu().cuMemUnmap_(m->va, m->size);
        cu().cuMemAddressFree_(m->va, m->size);
    }
    if (m->handle)
    {
        cu().cuMemRelease_(m->handle);
    }
    delete m;
}

struct mxlGpuCudaUploader_t
{
    int ordinal = 0;
    CUstream stream = nullptr;
    unsigned registerFlags = 0;
    std::map<uintptr_t, uintptr_t> ranges; // registered page ranges: begin -> end (disjoint)

    bool overlaps(uintptr_t b, uintptr_t e) const
    {
        auto it = ranges.upper_bound(b);
        if (it != ranges.begin() && std::prev(it)->second > b)
        {
            return true;
        }
        return it != ranges.end() && it->first < e;
    }

    // Registers the pages of [p, p + size) unless any of them is registered already.
    bool add(void const* p, uint64_t size)
    {
        uintptr_t b = reinterpret_cast<uintptr_t>(p) & ~uintptr_t{4095};
        uintptr_t e = (reinterpret_cast<uintptr_t>(p) + size + 4095) & ~uintptr_t{4095};
        if (overlaps(b, e))
        {
            return false;
        }
        if (cu().cuMemHostRegister_(reinterpret_cast<void*>(b), e - b, registerFlags) != CUDA_SUCCESS)
        {
            return false;
        }
        ranges[b] = e;
        return true;
    }
};

extern "C" mxlGpuStatus mxlGpuCudaCreateUploader(int ordinal, mxlGpuCudaUploader* uploader)
{
    if (!uploader)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    if (!cu().ok || !bindDevice(ordinal))
    {
        return MXL_GPU_ERR_NO_CUDA;
    }
    auto* u = new mxlGpuCudaUploader_t;
    u->ordinal = ordinal;
    CUdevice dev{};
    int ro = 0;
    if (cu().cuDeviceGet_(&dev, ordinal) == CUDA_SUCCESS)
    {
        cu().cuDeviceGetAttribute_(&ro, CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED, dev);
    }
    // Read-only: the MXL tmpfs mapping of a host grain may be read-only.
    u->registerFlags = ro ? CU_MEMHOSTREGISTER_READ_ONLY : 0;
    if (cu().cuStreamCreate_(&u->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
    {
        delete u;
        return MXL_GPU_ERR_NO_CUDA;
    }
    *uploader = u;
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuCudaRegisterHost(mxlGpuCudaUploader u, void const* src, uint64_t size)
{
    if (!u || !src || size == 0)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    if (!bindDevice(u->ordinal))
    {
        return MXL_GPU_ERR_NO_CUDA;
    }
    uintptr_t b = reinterpret_cast<uintptr_t>(src) & ~uintptr_t{4095};
    uintptr_t e = (reinterpret_cast<uintptr_t>(src) + size + 4095) & ~uintptr_t{4095};
    auto it = u->ranges.upper_bound(b);
    if (it != u->ranges.begin() && std::prev(it)->first <= b && std::prev(it)->second >= e)
    {
        return MXL_GPU_OK; // registered already
    }
    return u->add(src, size) ? MXL_GPU_OK : MXL_GPU_ERR_SYSTEM;
}

extern "C" mxlGpuStatus mxlGpuCudaUpload(mxlGpuCudaUploader u, uint64_t devicePtr, void const* src, uint64_t size)
{
    if (!u || !src || !devicePtr)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    if (size == 0)
    {
        return MXL_GPU_OK;
    }
    if (!bindDevice(u->ordinal))
    {
        return MXL_GPU_ERR_NO_CUDA;
    }
    uintptr_t b = reinterpret_cast<uintptr_t>(src), e = b + size;
    u->add(src, size); // only when none of its pages is registered yet
    // A copy must not straddle registered and unregistered memory: split it at
    // the registered ranges' edges.
    uintptr_t at = b;
    auto it = u->ranges.upper_bound(b);
    if (it != u->ranges.begin())
    {
        --it;
    }
    while (at < e)
    {
        while (it != u->ranges.end() && it->second <= at)
        {
            ++it;
        }
        uintptr_t to;
        if (it != u->ranges.end() && it->first <= at)
        {
            to = std::min<uintptr_t>(e, it->second); // inside a registered range
        }
        else
        {
            to = it != u->ranges.end() ? std::min<uintptr_t>(e, it->first) : e; // up to the next one
        }
        if (cu().cuMemcpyHtoDAsync_(devicePtr + (at - b), reinterpret_cast<void const*>(at), to - at, u->stream) != CUDA_SUCCESS)
        {
            cu().cuStreamSynchronize_(u->stream);
            return MXL_GPU_ERR_SYSTEM;
        }
        at = to;
    }
    return cu().cuStreamSynchronize_(u->stream) == CUDA_SUCCESS ? MXL_GPU_OK : MXL_GPU_ERR_SYSTEM;
}

extern "C" void mxlGpuCudaReleaseUploader(mxlGpuCudaUploader u)
{
    if (!u)
    {
        return;
    }
    if (cu().ok && bindDevice(u->ordinal))
    {
        if (u->stream)
        {
            cu().cuStreamSynchronize_(u->stream);
            cu().cuStreamDestroy_(u->stream);
        }
        for (auto& [b, e] : u->ranges)
        {
            cu().cuMemHostUnregister_(reinterpret_cast<void*>(b));
        }
    }
    delete u;
}

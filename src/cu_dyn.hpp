// SPDX-License-Identifier: MIT
// The CUDA driver API, loaded from libcuda.so.1 at runtime (the NVIDIA
// container runtime mounts it), so the spike builds without the toolkit.
#pragma once

#include <cuda.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#define CU_XSTR(x) CU_STR(x)
#define CU_STR(x) #x

#define CU_FUNCS(X)                     \
    X(cuInit)                           \
    X(cuGetErrorName)                   \
    X(cuDeviceGet)                      \
    X(cuDeviceGetCount)                 \
    X(cuDeviceGetAttribute)             \
    X(cuDeviceGetUuid_v2)               \
    X(cuDevicePrimaryCtxRetain)         \
    X(cuDevicePrimaryCtxSetFlags)       \
    X(cuCtxSetCurrent)                  \
    X(cuStreamCreate)                   \
    X(cuStreamSynchronize)              \
    X(cuStreamDestroy)                  \
    X(cuMemGetInfo)                     \
    X(cuMemAlloc)                       \
    X(cuMemFree)                        \
    X(cuMemAllocHost)                   \
    X(cuMemFreeHost)                    \
    X(cuMemHostRegister)                \
    X(cuMemHostUnregister)              \
    X(cuMemcpyHtoDAsync)                \
    X(cuMemcpyDtoHAsync)                \
    X(cuMemcpyDtoH)                     \
    X(cuMemcpyDtoDAsync)                \
    X(cuMemsetD32Async)                 \
    X(cuMemCreate)                      \
    X(cuMemRelease)                     \
    X(cuMemExportToShareableHandle)     \
    X(cuMemImportFromShareableHandle)   \
    X(cuMemAddressReserve)              \
    X(cuMemAddressFree)                 \
    X(cuMemMap)                         \
    X(cuMemUnmap)                       \
    X(cuMemSetAccess)                   \
    X(cuMemGetAllocationGranularity) \
    X(cuCtxGetCurrent)

namespace cu
{
#define CU_DECL(n) inline decltype(&n) p_##n = nullptr;
    CU_FUNCS(CU_DECL)
#undef CU_DECL

    inline void load()
    {
        void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib)
        {
            std::fprintf(stderr, "libcuda.so.1: %s\n", dlerror());
            std::exit(75);
        }
#define CU_LOAD(n)                                                              \
    p_##n = reinterpret_cast<decltype(p_##n)>(dlsym(lib, CU_XSTR(n)));          \
    if (!p_##n)                                                                 \
    {                                                                           \
        std::fprintf(stderr, "libcuda.so.1 has no %s\n", CU_XSTR(n));           \
        std::exit(75);                                                          \
    }
        CU_FUNCS(CU_LOAD)
#undef CU_LOAD
    }

    inline std::string err(CUresult r)
    {
        char const* s = nullptr;
        if (p_cuGetErrorName && p_cuGetErrorName(r, &s) == CUDA_SUCCESS && s)
        {
            return s;
        }
        return "CUresult " + std::to_string(static_cast<int>(r));
    }
}

#define CU(n) cu::p_##n

// Fatal on error: for set-up calls only.
#define CK(call)                                                                                       \
    do                                                                                                 \
    {                                                                                                  \
        CUresult r_ = (call);                                                                          \
        if (r_ != CUDA_SUCCESS)                                                                        \
        {                                                                                              \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cu::err(r_).c_str());     \
            std::exit(70);                                                                             \
        }                                                                                              \
    } while (0)

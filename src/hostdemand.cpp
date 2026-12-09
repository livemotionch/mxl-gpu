// SPDX-License-Identifier: MIT
// Host demand through core MXL's public API, loaded at run time (libmxl is
// already in the writer's process; libmxl-gpu does not link it).
#include "internal.hpp"

#include <dlfcn.h>

using namespace mxlgpu;

namespace
{
    // mxlFlowRuntimeInfo (flowinfo.h), 64 bytes.
    struct RuntimeInfo
    {
        uint64_t headIndex;
        uint64_t lastWriteTime;
        uint64_t lastReadTime;
        uint8_t reserved[40];
    };
    static_assert(sizeof(RuntimeInfo) == 64);

    using CreateReader = int (*)(void*, char const*, char const*, void**);
    using GetRuntime = int (*)(void*, RuntimeInfo*);
    using ReleaseReader = int (*)(void*, void*);

    struct Api
    {
        CreateReader create = nullptr;
        GetRuntime runtime = nullptr;
        ReleaseReader release = nullptr;
        bool ok = false;

        Api()
        {
            void* lib = nullptr;
            for (char const* n : {"libmxl.so.1", "libmxl.so", "libmxl.so.0"})
            {
                if ((lib = ::dlopen(n, RTLD_NOW | RTLD_NOLOAD)) || (lib = ::dlopen(n, RTLD_NOW)))
                {
                    break;
                }
            }
            if (!lib)
            {
                return;
            }
            create = reinterpret_cast<CreateReader>(::dlsym(lib, "mxlCreateFlowReader"));
            runtime = reinterpret_cast<GetRuntime>(::dlsym(lib, "mxlFlowReaderGetRuntimeInfo"));
            release = reinterpret_cast<ReleaseReader>(::dlsym(lib, "mxlReleaseFlowReader"));
            ok = create && runtime && release;
        }
    };

    Api const& api()
    {
        static Api a;
        return a;
    }
}

struct mxlGpuHostDemand_t
{
    void* instance = nullptr;
    void* reader = nullptr; // a core reader that never reads grains: lastReadTime only
    int hostFd = -1;        // ${domain}/.mxl-gpu/${flowId}/host (0.2), probed
};

extern "C" mxlGpuStatus mxlGpuCreateHostDemand(void* mxlInstance, char const* flowId, mxlGpuHostDemand* demand)
{
    if (!mxlInstance || !validFlowId(flowId) || !demand)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    if (!api().ok)
    {
        return MXL_GPU_ERR_SYSTEM;
    }
    void* r = nullptr;
    if (api().create(mxlInstance, flowId, "", &r) != 0)
    {
        return MXL_GPU_ERR_NOT_READY;
    }
    *demand = new mxlGpuHostDemand_t{mxlInstance, r, -1};
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuCreateHostDemandEx(void* mxlInstance, char const* domain, char const* flowId, mxlGpuHostDemand* demand)
{
    if (!domain)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    mxlGpuStatus s = mxlGpuCreateHostDemand(mxlInstance, flowId, demand);
    if (s != MXL_GPU_OK)
    {
        return s;
    }
    std::string p = hostLockPath(domain, flowId);
    mkdirs(p.substr(0, p.rfind('/')));
    (*demand)->hostFd = openLock(p, true);
    return MXL_GPU_OK;
}

extern "C" bool mxlGpuHostWanted(mxlGpuHostDemand d, uint64_t windowNs)
{
    if (!d)
    {
        return true; // unknown: write the host payload
    }
    // A GPU reader that wants the host payload (it holds the lock shared).
    if (d->hostFd >= 0)
    {
        if (::flock(d->hostFd, LOCK_EX | LOCK_NB) == 0)
        {
            ::flock(d->hostFd, LOCK_UN);
        }
        else
        {
            return true;
        }
    }
    RuntimeInfo rt{};
    if (api().runtime(d->reader, &rt) != 0)
    {
        return true;
    }
    uint64_t t = taiNow();
    return rt.lastReadTime >= t || t - rt.lastReadTime < windowNs;
}

extern "C" void mxlGpuReleaseHostDemand(mxlGpuHostDemand d)
{
    if (d)
    {
        api().release(d->instance, d->reader);
        if (d->hostFd >= 0)
        {
            ::close(d->hostFd);
        }
        delete d;
    }
}

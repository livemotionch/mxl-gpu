// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <dirent.h>
#include <poll.h>

#include <algorithm>

#include <thread>

using namespace mxlgpu;

struct mxlGpuWriter_t
{
    std::string dir;
    int nativeFd = -1;
    int fillFd = -1;
    int ringFd = -1;
    int lsock = -1;
    int memFd = -1;
    RingHdr* hdr = nullptr;
    Hello hello{};
    std::atomic<bool> running{false};
    std::thread acceptor;

    void acceptLoop()
    {
        while (running.load())
        {
            pollfd p{lsock, POLLIN, 0};
            if (::poll(&p, 1, 100) <= 0)
            {
                continue;
            }
            int c = ::accept4(lsock, nullptr, nullptr, SOCK_CLOEXEC);
            if (c < 0)
            {
                continue;
            }
            sendFd(c, &hello, sizeof(hello), memFd);
            ::close(c);
        }
    }

    void close()
    {
        if (hdr)
        {
            hdr->state.store(0);
            hdr->seq.fetch_add(1);
            futexWakeAll(&hdr->seq);
        }
        running = false;
        if (acceptor.joinable())
        {
            acceptor.join();
        }
        if (lsock >= 0)
        {
            ::close(lsock);
            ::unlink((dir + "/sock").c_str()); // we still hold the fill lock: it is ours
            lsock = -1;
        }
        if (hdr)
        {
            ::munmap(hdr, sizeof(RingHdr));
            hdr = nullptr;
        }
        for (int* fd : {&ringFd, &memFd})
        {
            if (*fd >= 0)
            {
                ::close(*fd);
                *fd = -1;
            }
        }
        for (int* fd : {&fillFd, &nativeFd})
        {
            if (*fd >= 0)
            {
                ::flock(*fd, LOCK_UN);
                ::close(*fd);
                *fd = -1;
            }
        }
    }
};

static bool lockWithin(int fd, int op, uint64_t timeoutNs)
{
    uint64_t end = taiNow() + timeoutNs;
    for (;;)
    {
        if (::flock(fd, op | LOCK_NB) == 0)
        {
            return true;
        }
        if (errno != EWOULDBLOCK || taiNow() >= end)
        {
            return false;
        }
        ::usleep(5'000);
    }
}

extern "C" mxlGpuStatus mxlGpuCreateWriter(char const* domain, char const* flowId, mxlGpuWriterConfig const* cfg, uint64_t lockTimeoutNs,
    mxlGpuWriter* writer)
{
    if (!domain || !validFlowId(flowId) || !cfg || !writer || cfg->version != 1 || cfg->handleType != MXL_GPU_HANDLE_CUDA_VMM_POSIX_FD ||
        cfg->fd < 0 || cfg->slotCount == 0 || cfg->slotCount > MAX_SLOTS || cfg->slotStride < cfg->grainSize || cfg->slotStride % 4096 != 0 ||
        cfg->allocSize < cfg->slotStride * cfg->slotCount)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    auto* w = new mxlGpuWriter_t;
    w->dir = copyDir(domain, flowId, cfg->deviceUuid);
    mkdirs(w->dir);
    bool native = cfg->flags & MXL_GPU_WRITER_NATIVE;
    if (native)
    {
        // Native first: agents see it and let go of the fill lock.
        w->nativeFd = openLock(w->dir + "/native", true);
        if (w->nativeFd < 0 || !lockWithin(w->nativeFd, LOCK_EX, lockTimeoutNs))
        {
            w->close();
            delete w;
            return MXL_GPU_ERR_LOCKED;
        }
    }
    w->fillFd = openLock(w->dir + "/fill", true);
    if (w->fillFd < 0 || !lockWithin(w->fillFd, LOCK_EX, native ? lockTimeoutNs : 0))
    {
        w->close();
        delete w;
        return MXL_GPU_ERR_LOCKED;
    }
    w->memFd = ::fcntl(cfg->fd, F_DUPFD_CLOEXEC, 0);
    w->hdr = mapRing(w->dir + "/ring", true, w->ringFd);
    if (w->memFd < 0 || !w->hdr)
    {
        w->close();
        delete w;
        return MXL_GPU_ERR_SYSTEM;
    }
    RingHdr* h = w->hdr;
    if (h->magic != RING_MAGIC || h->version != RING_VERSION)
    {
        std::memset(static_cast<void*>(h), 0, sizeof(RingHdr));
        h->magic = RING_MAGIC;
        h->version = RING_VERSION;
    }
    h->state.store(0);
    // New generation before any slot is touched: readers of the old memory see it.
    uint64_t gen = h->generation.fetch_add(1) + 1;
    for (auto& s : h->slots)
    {
        s.index.store(NO_INDEX);
    }
    h->headIndex.store(NO_INDEX);
    h->slotCount = cfg->slotCount;
    h->slotStride = cfg->slotStride;
    h->grainSize = cfg->grainSize;
    h->allocSize = cfg->allocSize;
    h->fillerPid = static_cast<uint32_t>(::getpid());

    w->hello = Hello{RING_MAGIC, RING_VERSION, gen, cfg->slotStride, cfg->grainSize, cfg->allocSize, cfg->slotCount, cfg->handleType, {}};
    std::memcpy(w->hello.uuid, cfg->deviceUuid, 16);

    std::string sp = w->dir + "/sock";
    sockaddr_un a;
    if (!sockAddr(sp, a))
    {
        w->close();
        delete w;
        return MXL_GPU_ERR_INVALID_ARG; // the path is too long for a Unix socket (108 bytes)
    }
    ::unlink(sp.c_str()); // we hold the fill lock: any socket there is stale
    w->lsock = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (w->lsock < 0 || ::bind(w->lsock, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0 || ::listen(w->lsock, 64) != 0)
    {
        w->close();
        delete w;
        return MXL_GPU_ERR_SYSTEM;
    }
    ::chmod(sp.c_str(), 0666);
    h->heartbeat.store(taiNow());
    h->state.store(1);
    h->seq.fetch_add(1);
    futexWakeAll(&h->seq);
    w->running = true;
    w->acceptor = std::thread([w] { w->acceptLoop(); });
    *writer = w;
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuWriterBeginGrain(mxlGpuWriter w, uint64_t index, uint64_t* offset)
{
    if (!w || !w->hdr || index == NO_INDEX)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    w->hdr->slots[index % w->hdr->slotCount].index.store(NO_INDEX, std::memory_order_seq_cst);
    if (offset)
    {
        *offset = (index % w->hdr->slotCount) * w->hdr->slotStride;
    }
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuWriterCommitGrain(mxlGpuWriter w, uint64_t index)
{
    if (!w || !w->hdr || index == NO_INDEX)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    RingHdr* h = w->hdr;
    auto& s = h->slots[index % h->slotCount];
    uint64_t t = taiNow();
    s.readyTime.store(t, std::memory_order_relaxed);
    s.index.store(index, std::memory_order_release);
    uint64_t head = h->headIndex.load();
    if (head == NO_INDEX || index > head)
    {
        h->headIndex.store(index, std::memory_order_release);
    }
    h->heartbeat.store(t, std::memory_order_relaxed);
    h->seq.fetch_add(1, std::memory_order_release);
    futexWakeAll(&h->seq);
    return MXL_GPU_OK;
}

extern "C" void mxlGpuWriterHeartbeat(mxlGpuWriter w)
{
    if (w && w->hdr)
    {
        w->hdr->heartbeat.store(taiNow(), std::memory_order_relaxed);
    }
}

extern "C" mxlGpuStatus mxlGpuWriterHasReaders(mxlGpuWriter w, bool* readers)
{
    if (!w || !readers)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    *readers = !lockFree(w->dir + "/demand", LOCK_EX);
    return MXL_GPU_OK;
}

uint32_t mxlgpu::wantedSlots(std::string const& copyDir)
{
    uint32_t best = 0;
    std::string d = copyDir + "/want";
    DIR* h = ::opendir(d.c_str());
    if (!h)
    {
        return 0;
    }
    while (auto* e = ::readdir(h))
    {
        std::string n = e->d_name;
        if (n == "." || n == ".." || (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0))
        {
            continue;
        }
        std::string p = d + "/" + n;
        int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
        {
            continue;
        }
        if (::flock(fd, LOCK_SH | LOCK_NB) == 0)
        {
            ::unlink(p.c_str()); // its reader is gone
        }
        else
        {
            char buf[32]{};
            ssize_t k = ::read(fd, buf, sizeof(buf) - 1);
            if (k > 0)
            {
                best = std::max<uint32_t>(best, static_cast<uint32_t>(std::min<unsigned long>(std::strtoul(buf, nullptr, 10), MAX_SLOTS)));
            }
        }
        ::close(fd);
    }
    ::closedir(h);
    return best;
}

extern "C" mxlGpuStatus mxlGpuWriterWantedSlots(mxlGpuWriter w, uint32_t* slots)
{
    if (!w || !slots)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    *slots = wantedSlots(w->dir);
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuWantedSlots(char const* domain, char const* flowId, uint8_t const deviceUuid[16], uint32_t* slots)
{
    if (!domain || !validFlowId(flowId) || !deviceUuid || !slots)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    *slots = wantedSlots(copyDir(domain, flowId, deviceUuid));
    return MXL_GPU_OK;
}

extern "C" uint64_t mxlGpuWriterGeneration(mxlGpuWriter w)
{
    return w ? w->hello.generation : 0;
}

extern "C" void mxlGpuReleaseWriter(mxlGpuWriter w)
{
    if (w)
    {
        w->close();
        delete w;
    }
}

extern "C" char const* mxlGpuStatusName(mxlGpuStatus s)
{
    switch (s)
    {
        case MXL_GPU_OK: return "MXL_GPU_OK";
        case MXL_GPU_ERR_NOT_READY: return "MXL_GPU_ERR_NOT_READY";
        case MXL_GPU_ERR_TOO_LATE: return "MXL_GPU_ERR_TOO_LATE";
        case MXL_GPU_ERR_TIMEOUT: return "MXL_GPU_ERR_TIMEOUT";
        case MXL_GPU_ERR_STALE: return "MXL_GPU_ERR_STALE";
        case MXL_GPU_ERR_INVALID_ARG: return "MXL_GPU_ERR_INVALID_ARG";
        case MXL_GPU_ERR_SYSTEM: return "MXL_GPU_ERR_SYSTEM";
        case MXL_GPU_ERR_LOCKED: return "MXL_GPU_ERR_LOCKED";
        case MXL_GPU_ERR_NO_CUDA: return "MXL_GPU_ERR_NO_CUDA";
        case MXL_GPU_ERR_OTHER_GPU: return "MXL_GPU_ERR_OTHER_GPU";
    }
    return "MXL_GPU_ERR_?";
}

// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <poll.h>

#include <mutex>
#include <thread>
#include <vector>

using namespace mxlgpu;

struct mxlGpuReader_t
{
    std::string dir;
    std::string hostPath;
    std::string wantPath;
    int wantFd = -1;
    int hostFd = -1;
    std::mutex hostMu;
    uint8_t uuid[16]{};
    uint64_t staleNs = 100'000'000;
    int demandFd = -1;

    std::mutex mu;          // guards fd/hello/hdr
    int fd = -1;            // the memory of `hello.generation`
    Hello hello{};
    int ringFd = -1;
    RingHdr* hdr = nullptr; // mapped once the ring exists (never unmapped before release)
    std::atomic<RingHdr*> hdrSeen{nullptr};
    std::atomic<int> native{-1}; // -1 not probed yet; probed by the worker (0.3)
    std::vector<std::pair<RingHdr*, int>> retired; // replaced ring mappings, unmapped at release

    std::atomic<bool> running{true};
    std::thread worker;

    // Connects and fetches the fd. Runs on the worker thread only: a frozen
    // filler must never stall the caller's media loop.
    void fetch()
    {
        sockaddr_un a;
        if (!sockAddr(dir + "/sock", a))
        {
            return;
        }
        int s = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (s < 0)
        {
            return;
        }
        if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0)
        {
            ::close(s);
            return;
        }
        pollfd p{s, POLLIN, 0};
        Hello h{};
        int got = -1;
        if (::poll(&p, 1, 1000) == 1)
        {
            got = recvFd(s, &h, sizeof(h));
        }
        ::close(s);
        if (got < 0)
        {
            return;
        }
        if (h.magic != RING_MAGIC || h.version != RING_VERSION || std::memcmp(h.uuid, uuid, 16) != 0)
        {
            ::close(got);
            return;
        }
        std::lock_guard<std::mutex> l(mu);
        if (fd >= 0)
        {
            ::close(fd);
        }
        fd = got;
        hello = h;
    }

    // An agent cleans up the directory of a flow that is gone; a reader that
    // waits for it again must hold the demand lock on the file that is there.
    void keepDemand()
    {
        struct stat a{}, b{};
        std::string path = dir + "/demand";
        if (::stat(path.c_str(), &a) == 0 && ::fstat(demandFd, &b) == 0 && a.st_ino == b.st_ino && a.st_dev == b.st_dev)
        {
            return;
        }
        mkdirs(dir);
        int fd = openLock(path, true);
        if (fd >= 0 && ::flock(fd, LOCK_SH) == 0)
        {
            ::flock(demandFd, LOCK_UN);
            ::close(demandFd);
            demandFd = fd;
        }
        else if (fd >= 0)
        {
            ::close(fd);
        }
    }

    void loop()
    {
        int tick = 0;
        while (running.load())
        {
            if (++tick % 100 == 0)
            {
                keepDemand();
            }
            if (tick % 10 == 1)
            {
                // A native writer holds `native` (protocol §4): its copy is in step
                // with its host grains. Probed here, never on the caller's thread.
                native.store(lockFree(dir + "/native", LOCK_EX) ? 0 : 1, std::memory_order_relaxed);
            }
            if (hdr)
            {
                // The ring file was replaced (cleaned up and created again): follow it.
                struct stat a{}, b{};
                if (::stat((dir + "/ring").c_str(), &a) == 0 && ::fstat(ringFd, &b) == 0 && a.st_ino != b.st_ino)
                {
                    int rfd = -1;
                    RingHdr* h = mapRing(dir + "/ring", false, rfd);
                    if (h)
                    {
                        std::lock_guard<std::mutex> l(mu);
                        retired.emplace_back(hdr, ringFd);
                        hdr = h;
                        ringFd = rfd;
                        hdrSeen.store(h, std::memory_order_release);
                    }
                }
            }
            if (!hdr)
            {
                int rfd = -1;
                RingHdr* h = mapRing(dir + "/ring", false, rfd);
                if (h)
                {
                    std::lock_guard<std::mutex> l(mu);
                    hdr = h;
                    ringFd = rfd;
                    hdrSeen.store(h, std::memory_order_release);
                }
            }
            bool want = false;
            if (hdr && hdr->magic == RING_MAGIC && hdr->state.load() == 1)
            {
                std::lock_guard<std::mutex> l(mu);
                want = fd < 0 || hello.generation != hdr->generation.load();
            }
            if (want)
            {
                fetch();
            }
            // 10 ms: a new filler (a grown ring, a takeover) is imported within a frame.
            ::usleep(10'000);
        }
    }
};

extern "C" mxlGpuStatus mxlGpuCreateReader(char const* domain, char const* flowId, uint8_t const deviceUuid[16], char const* options,
    mxlGpuReader* reader)
{
    if (!domain || !validFlowId(flowId) || !deviceUuid || !reader)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    auto* r = new mxlGpuReader_t;
    r->dir = copyDir(domain, flowId, deviceUuid);
    std::memcpy(r->uuid, deviceUuid, 16);
    r->staleNs = parseOption(options, "staleMs", 100) * 1'000'000ull;
    r->hostPath = hostLockPath(domain, flowId);
    mkdirs(r->dir);
    if (uint64_t slots = std::min<uint64_t>(parseOption(options, "slots", 0), MAX_SLOTS); slots > 0)
    {
        // Locked under a temporary name, then renamed: a filler never sees an
        // unlocked request of a live reader.
        mkdirs(r->dir + "/want");
        static std::atomic<uint32_t> counter{0};
        std::string base = r->dir + "/want/" + std::to_string(::getpid()) + "-" + std::to_string(counter.fetch_add(1));
        int fd = ::open((base + ".tmp").c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_TRUNC, 0664);
        if (fd >= 0 && ::flock(fd, LOCK_EX) == 0)
        {
            std::string n = std::to_string(slots) + "\n";
            (void)!::write(fd, n.data(), n.size());
            if (::rename((base + ".tmp").c_str(), base.c_str()) == 0)
            {
                r->wantFd = fd;
                r->wantPath = base;
            }
            else
            {
                ::close(fd);
            }
        }
        else if (fd >= 0)
        {
            ::close(fd);
        }
    }
    r->demandFd = openLock(r->dir + "/demand", true);
    if (r->demandFd < 0 || ::flock(r->demandFd, LOCK_SH) != 0)
    {
        if (r->demandFd >= 0)
        {
            ::close(r->demandFd);
        }
        delete r;
        return MXL_GPU_ERR_SYSTEM;
    }
    r->worker = std::thread([r] { r->loop(); });
    *reader = r;
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuReaderGetMemory(mxlGpuReader r, mxlGpuMemory* m)
{
    if (!r || !m)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> l(r->mu);
    if (r->fd < 0 || !r->hdr || r->hdr->state.load() != 1 || r->hdr->generation.load() != r->hello.generation)
    {
        return MXL_GPU_ERR_NOT_READY;
    }
    int d = ::fcntl(r->fd, F_DUPFD_CLOEXEC, 0);
    if (d < 0)
    {
        return MXL_GPU_ERR_SYSTEM;
    }
    std::memset(m, 0, sizeof(*m));
    m->version = 1;
    m->handleType = r->hello.handleType;
    m->fd = d;
    m->slotCount = r->hello.slotCount;
    m->slotStride = r->hello.slotStride;
    m->grainSize = r->hello.grainSize;
    m->allocSize = r->hello.allocSize;
    m->generation = r->hello.generation;
    std::memcpy(m->deviceUuid, r->hello.uuid, 16);
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuReaderWaitGrain(mxlGpuReader r, uint64_t generation, uint64_t index, uint64_t timeoutNs, uint64_t* offset,
    uint64_t* readyTime)
{
    if (!r)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    RingHdr* h = r->hdrSeen.load(std::memory_order_acquire);
    if (!h || h->slotCount == 0)
    {
        return MXL_GPU_ERR_NOT_READY;
    }
    uint64_t deadline = taiNow() + timeoutNs;
    auto& slot = h->slots[index % h->slotCount];
    for (;;)
    {
        if (h->state.load() != 1 || !fresh(h, r->staleNs))
        {
            return MXL_GPU_ERR_NOT_READY;
        }
        if (h->generation.load() != generation)
        {
            return MXL_GPU_ERR_STALE;
        }
        uint32_t seq = h->seq.load(std::memory_order_acquire);
        uint64_t got = slot.index.load(std::memory_order_acquire);
        if (got == index)
        {
            break;
        }
        if (got != NO_INDEX && got > index)
        {
            return MXL_GPU_ERR_TOO_LATE;
        }
        uint64_t t = taiNow();
        if (t >= deadline)
        {
            return MXL_GPU_ERR_TIMEOUT;
        }
        futexWait(&h->seq, seq, std::min<uint64_t>(deadline - t, 20'000'000));
    }
    if (offset)
    {
        *offset = (index % h->slotCount) * h->slotStride;
    }
    if (readyTime)
    {
        *readyTime = slot.readyTime.load(std::memory_order_relaxed);
    }
    // The generation again: the slot read above may be the old filler's.
    return h->generation.load() == generation ? MXL_GPU_OK : MXL_GPU_ERR_STALE;
}

extern "C" mxlGpuStatus mxlGpuReaderCheckGrain(mxlGpuReader r, uint64_t generation, uint64_t index)
{
    if (!r)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    RingHdr* h = r->hdrSeen.load(std::memory_order_acquire);
    if (!h || h->slotCount == 0)
    {
        return MXL_GPU_ERR_NOT_READY;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (h->slots[index % h->slotCount].index.load(std::memory_order_acquire) != index)
    {
        return MXL_GPU_ERR_TOO_LATE;
    }
    return h->generation.load() == generation ? MXL_GPU_OK : MXL_GPU_ERR_STALE;
}

extern "C" mxlGpuStatus mxlGpuReaderGetHead(mxlGpuReader r, uint64_t* head)
{
    if (!r || !head)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    RingHdr* h = r->hdrSeen.load(std::memory_order_acquire);
    if (!h || h->state.load() != 1)
    {
        return MXL_GPU_ERR_NOT_READY;
    }
    *head = h->headIndex.load();
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuReaderIsNative(mxlGpuReader r, bool* native)
{
    if (!r || !native)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    int n = r->native.load(std::memory_order_relaxed);
    if (n < 0)
    {
        n = lockFree(r->dir + "/native", LOCK_EX) ? 0 : 1;
        r->native.store(n, std::memory_order_relaxed);
    }
    *native = n == 1;
    return MXL_GPU_OK;
}

extern "C" mxlGpuStatus mxlGpuReaderWantHost(mxlGpuReader r, bool want)
{
    if (!r)
    {
        return MXL_GPU_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> l(r->hostMu);
    if (want && r->hostFd < 0)
    {
        mkdirs(r->hostPath.substr(0, r->hostPath.rfind('/')));
        int fd = openLock(r->hostPath, true);
        if (fd < 0 || ::flock(fd, LOCK_SH) != 0)
        {
            if (fd >= 0)
            {
                ::close(fd);
            }
            return MXL_GPU_ERR_SYSTEM;
        }
        r->hostFd = fd;
    }
    else if (!want && r->hostFd >= 0)
    {
        ::flock(r->hostFd, LOCK_UN);
        ::close(r->hostFd);
        r->hostFd = -1;
    }
    return MXL_GPU_OK;
}

extern "C" void mxlGpuReleaseReader(mxlGpuReader r)
{
    if (!r)
    {
        return;
    }
    mxlGpuReaderWantHost(r, false);
    if (r->wantFd >= 0)
    {
        ::unlink(r->wantPath.c_str());
        ::close(r->wantFd);
    }
    r->running = false;
    if (r->worker.joinable())
    {
        r->worker.join();
    }
    if (r->fd >= 0)
    {
        ::close(r->fd);
    }
    if (r->hdr)
    {
        ::munmap(r->hdr, sizeof(RingHdr));
    }
    for (auto& [h, fd] : r->retired)
    {
        ::munmap(h, sizeof(RingHdr));
        ::close(fd);
    }
    if (r->ringFd >= 0)
    {
        ::close(r->ringFd);
    }
    if (r->demandFd >= 0)
    {
        ::flock(r->demandFd, LOCK_UN);
        ::close(r->demandFd);
    }
    delete r;
}

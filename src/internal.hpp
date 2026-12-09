// SPDX-License-Identifier: MIT
// Shared layout and helpers of libmxl-gpu (not installed).
#pragma once

#include "mxl-gpu/gpu.h"

#include <fcntl.h>
#include <linux/futex.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <string>

namespace mxlgpu
{
    constexpr uint32_t RING_MAGIC = 0x4d584752; // "MXGR"
    constexpr uint32_t RING_VERSION = 1;
    constexpr uint32_t MAX_SLOTS = 64;
    constexpr uint64_t NO_INDEX = UINT64_MAX;

    struct Slot
    {
        std::atomic<uint64_t> index;     // grain index held, NO_INDEX while being written
        std::atomic<uint64_t> readyTime; // TAI ns when published
        uint64_t pad[2];
    };

    // The `ring` file. Version 1; fields are only ever appended.
    struct RingHdr
    {
        uint32_t magic;
        uint32_t version;
        std::atomic<uint64_t> generation; // +1 by every filler that takes over
        std::atomic<uint32_t> seq;        // futex word, +1 per publish and on state changes
        std::atomic<uint32_t> state;      // 1 while a filler runs
        std::atomic<uint64_t> heartbeat;  // filler's TAI ns
        std::atomic<uint64_t> headIndex;
        uint32_t slotCount;
        uint32_t fillerPid;
        uint64_t slotStride;
        uint64_t grainSize;
        uint64_t allocSize;
        Slot slots[MAX_SLOTS];
    };
    static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free);

    // What a filler sends with the fd. Version 1.
    struct Hello
    {
        uint32_t magic;
        uint32_t version;
        uint64_t generation;
        uint64_t slotStride;
        uint64_t grainSize;
        uint64_t allocSize;
        uint32_t slotCount;
        uint32_t handleType;
        uint8_t uuid[16];
    };

    inline uint64_t taiNow()
    {
        timespec ts;
        ::clock_gettime(CLOCK_TAI, &ts);
        return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ull + static_cast<uint64_t>(ts.tv_nsec);
    }

    inline std::string hex(uint8_t const* b, size_t n)
    {
        static char const* d = "0123456789abcdef";
        std::string s;
        for (size_t i = 0; i < n; ++i)
        {
            s += d[b[i] >> 4];
            s += d[b[i] & 15];
        }
        return s;
    }

    inline std::string copyDir(std::string const& domain, std::string const& flowId, uint8_t const uuid[16])
    {
        return domain + "/.mxl-gpu/" + flowId + "/g-" + hex(uuid, 4);
    }

    // ${domain}/.mxl-gpu/${flowId}/host: readers that need the host payload (0.2).
    inline std::string hostLockPath(std::string const& domain, std::string const& flowId)
    {
        return domain + "/.mxl-gpu/" + flowId + "/host";
    }

    // The largest slot count readers ask for in `copyDir`/want/ (0 if none).
    // A request is a file holding the count under its writer's exclusive flock;
    // a file whose lock is free belongs to a reader that is gone and is removed.
    uint32_t wantedSlots(std::string const& copyDir);

    inline bool validFlowId(char const* id)
    {
        if (!id || std::strlen(id) != 36)
        {
            return false;
        }
        for (size_t i = 0; i < 36; ++i)
        {
            char c = id[i];
            bool dash = i == 8 || i == 13 || i == 18 || i == 23;
            if (dash ? c != '-' : !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
            {
                return false;
            }
        }
        return true;
    }

    inline void mkdirs(std::string const& p)
    {
        for (size_t i = 1; i <= p.size(); ++i)
        {
            if (i == p.size() || p[i] == '/')
            {
                ::mkdir(p.substr(0, i).c_str(), 02775);
            }
        }
    }

    inline int openLock(std::string const& path, bool create)
    {
        return ::open(path.c_str(), (create ? (O_CREAT | O_RDWR) : O_RDONLY) | O_CLOEXEC, 0664);
    }

    // True when nobody holds `path` in a way that conflicts with `op` (a probe:
    // the lock is dropped again at once).
    inline bool lockFree(std::string const& path, int op)
    {
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
        {
            return true;
        }
        bool free = ::flock(fd, op | LOCK_NB) == 0;
        if (free)
        {
            ::flock(fd, LOCK_UN);
        }
        ::close(fd);
        return free;
    }

    inline void futexWait(std::atomic<uint32_t>* w, uint32_t val, uint64_t ns)
    {
        timespec ts{static_cast<time_t>(ns / 1'000'000'000ull), static_cast<long>(ns % 1'000'000'000ull)};
        ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(w), FUTEX_WAIT, val, &ts, nullptr, 0);
    }

    inline void futexWakeAll(std::atomic<uint32_t>* w)
    {
        ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(w), FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
    }

    inline bool sockAddr(std::string const& path, sockaddr_un& a)
    {
        std::memset(&a, 0, sizeof(a));
        a.sun_family = AF_UNIX;
        if (path.size() >= sizeof(a.sun_path))
        {
            return false;
        }
        std::memcpy(a.sun_path, path.c_str(), path.size());
        return true;
    }

    inline bool sendFd(int sock, void const* data, size_t len, int fd)
    {
        msghdr msg{};
        iovec iov{const_cast<void*>(data), len};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        alignas(cmsghdr) char buf[CMSG_SPACE(sizeof(int))]{};
        msg.msg_control = buf;
        msg.msg_controllen = sizeof(buf);
        cmsghdr* c = CMSG_FIRSTHDR(&msg);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(c), &fd, sizeof(int));
        return ::sendmsg(sock, &msg, MSG_NOSIGNAL) == static_cast<ssize_t>(len);
    }

    inline int recvFd(int sock, void* data, size_t len)
    {
        msghdr msg{};
        iovec iov{data, len};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        alignas(cmsghdr) char buf[CMSG_SPACE(sizeof(int))]{};
        msg.msg_control = buf;
        msg.msg_controllen = sizeof(buf);
        ssize_t n = ::recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
        cmsghdr* c = CMSG_FIRSTHDR(&msg);
        int fd = -1;
        if (c && c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS)
        {
            std::memcpy(&fd, CMSG_DATA(c), sizeof(int));
        }
        if (n != static_cast<ssize_t>(len))
        {
            if (fd >= 0)
            {
                ::close(fd);
            }
            return -1;
        }
        return fd;
    }

    // Maps the ring file (creates it when `create`). nullptr if it is not there.
    inline RingHdr* mapRing(std::string const& path, bool create, int& fdOut)
    {
        int fd = ::open(path.c_str(), (create ? (O_CREAT | O_RDWR) : O_RDWR) | O_CLOEXEC, 0664);
        if (fd < 0)
        {
            return nullptr;
        }
        struct stat st{};
        ::fstat(fd, &st);
        if (static_cast<size_t>(st.st_size) < sizeof(RingHdr))
        {
            if (!create || ::ftruncate(fd, sizeof(RingHdr)) != 0)
            {
                ::close(fd);
                return nullptr;
            }
        }
        void* p = ::mmap(nullptr, sizeof(RingHdr), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED)
        {
            ::close(fd);
            return nullptr;
        }
        fdOut = fd;
        return static_cast<RingHdr*>(p);
    }

    // Heartbeat age that cannot underflow (a beat newer than "now" is fresh).
    inline bool fresh(RingHdr const* h, uint64_t staleNs)
    {
        uint64_t beat = h->heartbeat.load(std::memory_order_acquire);
        uint64_t t = taiNow();
        return t <= beat || t - beat < staleNs;
    }

    inline uint64_t parseOption(char const* json, char const* key, uint64_t def)
    {
        if (!json)
        {
            return def;
        }
        std::string s(json), k = std::string("\"") + key + "\"";
        auto at = s.find(k);
        if (at == std::string::npos)
        {
            return def;
        }
        at = s.find(':', at + k.size());
        if (at == std::string::npos)
        {
            return def;
        }
        return std::strtoull(s.c_str() + at + 1, nullptr, 10);
    }
}

// The public structs are an ABI (Rust bindings mirror them).
static_assert(sizeof(mxlGpuMemory) == 128);
static_assert(sizeof(mxlGpuWriterConfig) == 128);

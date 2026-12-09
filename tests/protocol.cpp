// SPDX-License-Identifier: MIT
// Protocol tests without a GPU: a memfd stands in for the VRAM allocation.
#include "mxl-gpu/gpu.h"

#include <sys/file.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

static int failures = 0;
#define CHECK(c)                                                                \
    do                                                                          \
    {                                                                           \
        if (!(c))                                                               \
        {                                                                       \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                         \
        }                                                                       \
    } while (0)
#define EQ(a, b)                                                                                                   \
    do                                                                                                             \
    {                                                                                                              \
        auto va_ = (a);                                                                                            \
        auto vb_ = (b);                                                                                            \
        if (!(va_ == vb_))                                                                                         \
        {                                                                                                          \
            std::fprintf(stderr, "%s:%d: %s == %s failed (%lld vs %lld)\n", __FILE__, __LINE__, #a, #b, (long long)va_, (long long)vb_); \
            ++failures;                                                                                            \
        }                                                                                                          \
    } while (0)

static char const* FLOW = "5fbec3b1-1b0f-417d-9059-8b94a4710001";
static uint8_t const UUID[16] = {0xdd, 0x76, 0xe4, 0xa4, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
static uint8_t const OTHER[16] = {0xaa, 0x76, 0xe4, 0xa4, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
constexpr uint64_t GRAIN = 10000;
constexpr uint64_t STRIDE = 12288;
constexpr uint32_t SLOTS = 8;

static std::string domain()
{
    char tmpl[] = "/dev/shm/mxl-gpu-test-XXXXXX";
    char* d = ::mkdtemp(tmpl);
    if (!d)
    {
        std::perror("mkdtemp");
        std::exit(2);
    }
    return d;
}

static int memory(uint8_t fill)
{
    int fd = ::memfd_create("mxl-gpu-test", MFD_CLOEXEC);
    size_t size = STRIDE * SLOTS;
    if (::ftruncate(fd, size) != 0)
    {
        std::exit(2);
    }
    void* p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    std::memset(p, fill, size);
    ::munmap(p, size);
    return fd;
}

static mxlGpuWriterConfig config(int fd, uint32_t flags, uint8_t const* uuid = UUID)
{
    mxlGpuWriterConfig c{};
    c.version = 1;
    c.flags = flags;
    c.handleType = MXL_GPU_HANDLE_CUDA_VMM_POSIX_FD;
    c.fd = fd;
    c.slotCount = SLOTS;
    c.slotStride = STRIDE;
    c.grainSize = GRAIN;
    c.allocSize = STRIDE * SLOTS;
    std::memcpy(c.deviceUuid, uuid, 16);
    return c;
}

static bool memoryWithin(mxlGpuReader r, mxlGpuMemory& m, int ms = 2000)
{
    for (int i = 0; i < ms / 10; ++i)
    {
        if (mxlGpuReaderGetMemory(r, &m) == MXL_GPU_OK)
        {
            return true;
        }
        ::usleep(10'000);
    }
    return false;
}

static void basics()
{
    std::string d = domain();
    mxlGpuReader r = nullptr;
    EQ(mxlGpuCreateReader(d.c_str(), FLOW, UUID, nullptr, &r), MXL_GPU_OK);
    mxlGpuMemory m{};
    EQ(mxlGpuReaderGetMemory(r, &m), MXL_GPU_ERR_NOT_READY); // no filler yet
    uint64_t off = 0;
    EQ(mxlGpuReaderWaitGrain(r, 1, 5, 1000, &off, nullptr), MXL_GPU_ERR_NOT_READY);

    int mfd = memory(0x5a);
    auto cfg = config(mfd, 0);
    mxlGpuWriter w = nullptr;
    EQ(mxlGpuCreateWriter(d.c_str(), FLOW, &cfg, 0, &w), MXL_GPU_OK);
    ::close(mfd);
    bool readers = false;
    EQ(mxlGpuWriterHasReaders(w, &readers), MXL_GPU_OK);
    CHECK(readers);

    CHECK(memoryWithin(r, m));
    EQ(m.generation, mxlGpuWriterGeneration(w));
    EQ(m.slotCount, SLOTS);
    EQ(m.slotStride, STRIDE);
    EQ(m.grainSize, GRAIN);
    CHECK(std::memcmp(m.deviceUuid, UUID, 16) == 0);
    // The fd is the writer's memory.
    void* p = ::mmap(nullptr, STRIDE * SLOTS, PROT_READ, MAP_SHARED, m.fd, 0);
    CHECK(p != MAP_FAILED && static_cast<uint8_t*>(p)[STRIDE * 3 + 7] == 0x5a);
    ::munmap(p, STRIDE * SLOTS);
    ::close(m.fd);

    uint64_t g = m.generation;
    EQ(mxlGpuReaderWaitGrain(r, g, 10, 2'000'000, &off, nullptr), MXL_GPU_ERR_TIMEOUT);
    uint64_t woff = 0;
    EQ(mxlGpuWriterBeginGrain(w, 10, &woff), MXL_GPU_OK);
    EQ(woff, (10 % SLOTS) * STRIDE);
    EQ(mxlGpuReaderWaitGrain(r, g, 10, 2'000'000, &off, nullptr), MXL_GPU_ERR_TIMEOUT); // begun, not published
    EQ(mxlGpuWriterCommitGrain(w, 10), MXL_GPU_OK);
    uint64_t ready = 0;
    EQ(mxlGpuReaderWaitGrain(r, g, 10, 0, &off, &ready), MXL_GPU_OK);
    EQ(off, woff);
    CHECK(ready > 0);
    EQ(mxlGpuReaderCheckGrain(r, g, 10), MXL_GPU_OK);
    uint64_t head = 0;
    EQ(mxlGpuReaderGetHead(r, &head), MXL_GPU_OK);
    EQ(head, 10u);

    // The slot is reused for grain 18 while a reader holds 10.
    EQ(mxlGpuWriterBeginGrain(w, 18, &woff), MXL_GPU_OK);
    EQ(mxlGpuReaderCheckGrain(r, g, 10), MXL_GPU_ERR_TOO_LATE);
    EQ(mxlGpuWriterCommitGrain(w, 18), MXL_GPU_OK);
    EQ(mxlGpuReaderWaitGrain(r, g, 10, 0, &off, nullptr), MXL_GPU_ERR_TOO_LATE);

    // A waiting reader is woken by the commit.
    std::atomic<int> st{-1};
    std::thread t([&] { st = mxlGpuReaderWaitGrain(r, g, 11, 1'000'000'000, &off, nullptr); });
    ::usleep(30'000);
    mxlGpuWriterBeginGrain(w, 11, nullptr);
    mxlGpuWriterCommitGrain(w, 11);
    t.join();
    EQ(st.load(), MXL_GPU_OK);

    // Another filler is refused while this one runs.
    int mfd2 = memory(0);
    auto cfg2 = config(mfd2, 0);
    mxlGpuWriter w2 = nullptr;
    EQ(mxlGpuCreateWriter(d.c_str(), FLOW, &cfg2, 0, &w2), MXL_GPU_ERR_LOCKED);

    // The filler goes: readers see NOT_READY; a new one takes over with a new generation.
    mxlGpuReleaseWriter(w);
    EQ(mxlGpuReaderWaitGrain(r, g, 12, 1000, &off, nullptr), MXL_GPU_ERR_NOT_READY);
    EQ(mxlGpuCreateWriter(d.c_str(), FLOW, &cfg2, 0, &w2), MXL_GPU_OK);
    ::close(mfd2);
    EQ(mxlGpuWriterGeneration(w2), g + 1);
    EQ(mxlGpuReaderWaitGrain(r, g, 12, 1000, &off, nullptr), MXL_GPU_ERR_STALE);
    EQ(mxlGpuReaderCheckGrain(r, g, 11), MXL_GPU_ERR_TOO_LATE); // slots were reset
    CHECK(memoryWithin(r, m));
    EQ(m.generation, g + 1);
    p = ::mmap(nullptr, STRIDE * SLOTS, PROT_READ, MAP_SHARED, m.fd, 0);
    CHECK(p != MAP_FAILED && static_cast<uint8_t*>(p)[0] == 0); // the new memory
    ::munmap(p, STRIDE * SLOTS);
    ::close(m.fd);

    mxlGpuReleaseReader(r);
    EQ(mxlGpuWriterHasReaders(w2, &readers), MXL_GPU_OK);
    CHECK(!readers);
    mxlGpuReleaseWriter(w2);
    (void)!std::system(("rm -rf " + d).c_str());
}

static void native()
{
    std::string d = domain();
    int mfd = memory(1);
    auto agentCfg = config(mfd, 0);
    mxlGpuWriter agent = nullptr;
    EQ(mxlGpuCreateWriter(d.c_str(), FLOW, &agentCfg, 0, &agent), MXL_GPU_OK);
    mxlGpuReader r = nullptr;
    EQ(mxlGpuCreateReader(d.c_str(), FLOW, UUID, nullptr, &r), MXL_GPU_OK);
    bool isNative = true;
    EQ(mxlGpuReaderIsNative(r, &isNative), MXL_GPU_OK);
    CHECK(!isNative); // an agent's copy
    // A native writer waits for the agent to let go (here: after 100 ms).
    std::thread letGo([&] {
        ::usleep(100'000);
        mxlGpuReleaseWriter(agent);
    });
    auto nativeCfg = config(mfd, MXL_GPU_WRITER_NATIVE);
    mxlGpuWriter w = nullptr;
    EQ(mxlGpuCreateWriter(d.c_str(), FLOW, &nativeCfg, 2'000'000'000, &w), MXL_GPU_OK);
    letGo.join();
    ::usleep(250'000); // the reader probes every ~100 ms
    EQ(mxlGpuReaderIsNative(r, &isNative), MXL_GPU_OK);
    CHECK(isNative);
    // While it runs, an agent is refused.
    mxlGpuWriter again = nullptr;
    EQ(mxlGpuCreateWriter(d.c_str(), FLOW, &agentCfg, 0, &again), MXL_GPU_ERR_LOCKED);
    // A native writer that cannot get the lock in time gives up.
    mxlGpuWriter second = nullptr;
    EQ(mxlGpuCreateWriter(d.c_str(), FLOW, &nativeCfg, 50'000'000, &second), MXL_GPU_ERR_LOCKED);
    mxlGpuReleaseWriter(w);
    ::usleep(250'000);
    EQ(mxlGpuReaderIsNative(r, &isNative), MXL_GPU_OK);
    CHECK(!isNative);
    mxlGpuReleaseReader(r);
    ::close(mfd);
    (void)!std::system(("rm -rf " + d).c_str());
}

static void staleAndGpu()
{
    std::string d = domain();
    int mfd = memory(2);
    auto cfg = config(mfd, 0);
    mxlGpuWriter w = nullptr;
    EQ(mxlGpuCreateWriter(d.c_str(), FLOW, &cfg, 0, &w), MXL_GPU_OK);
    ::close(mfd);
    mxlGpuReader r = nullptr;
    EQ(mxlGpuCreateReader(d.c_str(), FLOW, UUID, "{\"staleMs\": 50}", &r), MXL_GPU_OK);
    mxlGpuMemory m{};
    CHECK(memoryWithin(r, m));
    ::close(m.fd);
    mxlGpuWriterBeginGrain(w, 3, nullptr);
    mxlGpuWriterCommitGrain(w, 3);
    uint64_t off = 0;
    EQ(mxlGpuReaderWaitGrain(r, m.generation, 3, 0, &off, nullptr), MXL_GPU_OK);
    ::usleep(120'000); // no heartbeat: the filler looks dead
    EQ(mxlGpuReaderWaitGrain(r, m.generation, 3, 0, &off, nullptr), MXL_GPU_ERR_NOT_READY);
    mxlGpuWriterHeartbeat(w);
    EQ(mxlGpuReaderWaitGrain(r, m.generation, 3, 0, &off, nullptr), MXL_GPU_OK);

    // A reader of another GPU's copy never gets this memory (another directory).
    mxlGpuReader other = nullptr;
    EQ(mxlGpuCreateReader(d.c_str(), FLOW, OTHER, nullptr, &other), MXL_GPU_OK);
    mxlGpuMemory m2{};
    CHECK(!memoryWithin(other, m2, 200));
    mxlGpuReleaseReader(other);
    mxlGpuReleaseReader(r);
    mxlGpuReleaseWriter(w);

    // Bad arguments.
    mxlGpuReader bad = nullptr;
    EQ(mxlGpuCreateReader(d.c_str(), "not-a-flow-id", UUID, nullptr, &bad), MXL_GPU_ERR_INVALID_ARG);
    auto c2 = config(3, 0);
    c2.slotStride = 1000; // not a multiple of 4096, smaller than a grain
    mxlGpuWriter bw = nullptr;
    EQ(mxlGpuCreateWriter(d.c_str(), FLOW, &c2, 0, &bw), MXL_GPU_ERR_INVALID_ARG);
    (void)!std::system(("rm -rf " + d).c_str());
}

static bool lockHeld(std::string const& path)
{
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
    {
        return false;
    }
    bool free = ::flock(fd, LOCK_EX | LOCK_NB) == 0;
    ::close(fd);
    return !free;
}

static void wantsAndHost()
{
    std::string d = domain();
    int mfd = memory(3);
    auto cfg = config(mfd, 0);
    mxlGpuWriter w = nullptr;
    EQ(mxlGpuCreateWriter(d.c_str(), FLOW, &cfg, 0, &w), MXL_GPU_OK);
    ::close(mfd);
    uint32_t slots = 99;
    EQ(mxlGpuWriterWantedSlots(w, &slots), MXL_GPU_OK);
    EQ(slots, 0u);
    mxlGpuReader plain = nullptr, recorder = nullptr, deep = nullptr;
    EQ(mxlGpuCreateReader(d.c_str(), FLOW, UUID, nullptr, &plain), MXL_GPU_OK);
    EQ(mxlGpuCreateReader(d.c_str(), FLOW, UUID, "{\"slots\": 15}", &recorder), MXL_GPU_OK);
    EQ(mxlGpuWriterWantedSlots(w, &slots), MXL_GPU_OK);
    EQ(slots, 15u);
    EQ(mxlGpuCreateReader(d.c_str(), FLOW, UUID, "{\"slots\": 500}", &deep), MXL_GPU_OK); // capped
    EQ(mxlGpuWriterWantedSlots(w, &slots), MXL_GPU_OK);
    EQ(slots, 64u);
    mxlGpuReleaseReader(deep);
    EQ(mxlGpuWantedSlots(d.c_str(), FLOW, UUID, &slots), MXL_GPU_OK);
    EQ(slots, 15u);
    EQ(mxlGpuWantedSlots(d.c_str(), FLOW, OTHER, &slots), MXL_GPU_OK); // another GPU's copy
    EQ(slots, 0u);

    // A reader that dies without releasing: its request no longer counts.
    pid_t pid = ::fork();
    if (pid == 0)
    {
        mxlGpuReader r = nullptr;
        mxlGpuCreateReader(d.c_str(), FLOW, UUID, "{\"slots\": 40}", &r);
        ::_exit(0);
    }
    int st = 0;
    ::waitpid(pid, &st, 0);
    EQ(mxlGpuWriterWantedSlots(w, &slots), MXL_GPU_OK);
    EQ(slots, 15u);

    // Host payload wanted by a GPU reader: the lock next to the copies.
    std::string host = d + "/.mxl-gpu/" + FLOW + "/host";
    CHECK(!lockHeld(host));
    EQ(mxlGpuReaderWantHost(plain, true), MXL_GPU_OK);
    EQ(mxlGpuReaderWantHost(plain, true), MXL_GPU_OK); // idempotent
    CHECK(lockHeld(host));
    EQ(mxlGpuReaderWantHost(recorder, true), MXL_GPU_OK);
    EQ(mxlGpuReaderWantHost(plain, false), MXL_GPU_OK);
    CHECK(lockHeld(host)); // the recorder still wants it
    mxlGpuReleaseReader(recorder); // release drops it too
    CHECK(!lockHeld(host));
    EQ(mxlGpuWriterWantedSlots(w, &slots), MXL_GPU_OK);
    EQ(slots, 0u);
    mxlGpuReleaseReader(plain);
    mxlGpuReleaseWriter(w);
    (void)!std::system(("rm -rf " + d).c_str());
}

int main()
{
    basics();
    native();
    staleAndGpu();
    wantsAndHost();
    if (failures)
    {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("protocol: all passed\n");
    return 0;
}

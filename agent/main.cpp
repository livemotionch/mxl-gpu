// SPDX-License-Identifier: MIT
// mxl-gpu-agent: fills the GPU copies of host MXL flows that readers want.
//
// One process per host, for every GPU it can see. It scans the MXL domains,
// and for every copy (flow, GPU) whose demand lock is held, whose flow is
// active and that no native writer fills, it uploads each grain into a VRAM
// ring as the writer commits its lines (validSlices), straight from libmxl's
// read-only mapping (CU_MEMHOSTREGISTER_READ_ONLY; a staging copy otherwise).
// It frees a copy a grace time after its last reader, and removes the
// directories of flows that are gone.
//
//   mxl-gpu-agent [--root /Volumes/mxl | --domain D ...] [--slots 8] [--grace-ms 1000]
//                 [--poll-ms 50] [--stats-s 10] [--upload register|staging]
//
// Logs one JSON object per line: events and, every --stats-s, the copies.
#include "cu_dyn.hpp"
#include "internal.hpp"

#include <mxl/flow.h>
#include <mxl/mxl.h>
#include <mxl/time.h>

#include <dirent.h>

#include <algorithm>
#include <csignal>
#include <cstdarg>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef MXL_GPU_AGENT_VERSION
#   define MXL_GPU_AGENT_VERSION "0.2.0"
#endif

namespace
{
    volatile sig_atomic_t g_stop = 0;
    std::mutex g_out;

    void emit(char const* fmt, ...)
    {
        char body[8192];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(body, sizeof(body), fmt, ap);
        va_end(ap);
        timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        std::lock_guard<std::mutex> l(g_out);
        std::printf("{\"t\":%.3f,\"role\":\"mxl-gpu-agent\",%s}\n", ts.tv_sec + ts.tv_nsec / 1e9, body);
        std::fflush(stdout);
    }

    struct Options
    {
        std::string root = "/Volumes/mxl";
        std::vector<std::string> domains;
        uint32_t slots = 8;
        uint64_t graceNs = 1'000'000'000;
        uint64_t pollNs = 50'000'000;
        uint64_t statsNs = 10'000'000'000;
        uint64_t gcAfterNs = 60'000'000'000;
        std::string upload = "register";
    };

    struct Gpu
    {
        int ordinal;
        uint8_t uuid[16];
        std::string uuid8;
        CUcontext ctx;
    };

    struct Lat
    {
        std::vector<uint64_t> v;
        double pct(double p)
        {
            if (v.empty())
            {
                return -1;
            }
            std::sort(v.begin(), v.end());
            return v[std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5))] / 1e6;
        }
    };

    struct Job
    {
        std::string domain, flow, dir;
        Gpu const* gpu = nullptr;
        std::thread thr;
        std::atomic<bool> stop{false}, done{false};
        uint64_t lastReaders = 0;
        std::atomic<uint64_t> uploads{0}, invalid{0}, late{0}, overrun{0}, abandoned{0}, generation{0};
        std::mutex mu;
        Lat tail; // frame end -> on the GPU
        std::string mode;
        uint64_t vram = 0;
    };

    // Registers libmxl's read-only grain mappings for DMA once.
    struct HostReg
    {
        std::unordered_map<uint8_t const*, bool> done;
        bool broken = false;
        std::string error;
        bool ensure(uint8_t const* p, size_t size)
        {
            if (broken)
            {
                return false;
            }
            auto it = done.find(p);
            if (it != done.end())
            {
                return it->second;
            }
            CUresult r = CU(cuMemHostRegister)(const_cast<uint8_t*>(p), (size + 4095) & ~size_t{4095}, CU_MEMHOSTREGISTER_READ_ONLY);
            done[p] = r == CUDA_SUCCESS;
            if (r != CUDA_SUCCESS)
            {
                broken = true;
                error = cu::err(r);
            }
            return r == CUDA_SUCCESS;
        }
        void release()
        {
            for (auto& [p, ok] : done)
            {
                if (ok)
                {
                    CU(cuMemHostUnregister)(const_cast<uint8_t*>(p));
                }
            }
            done.clear();
        }
    };

    void runJob(Job& j, mxlInstance inst, Options const& o)
    {
        CU(cuCtxSetCurrent)(j.gpu->ctx);
        CUstream st{};
        CU(cuStreamCreate)(&st, CU_STREAM_NON_BLOCKING);
        auto finish = [&](char const* why) {
            if (why)
            {
                emit("\"ev\":\"copy-end\",\"domain\":\"%s\",\"flow\":\"%s\",\"gpu\":\"%s\",\"why\":\"%s\"", j.domain.c_str(), j.flow.c_str(),
                    j.gpu->uuid8.c_str(), why);
            }
            j.done = true;
        };

        mxlFlowReader r = nullptr;
        if (mxlCreateFlowReader(inst, j.flow.c_str(), "", &r) != MXL_STATUS_OK)
        {
            return finish("no reader");
        }
        mxlFlowConfigInfo cfgInfo{};
        mxlFlowReaderGetConfigInfo(r, &cfgInfo);
        if (cfgInfo.common.format != MXL_DATA_FORMAT_VIDEO && cfgInfo.common.format != MXL_DATA_FORMAT_DATA)
        {
            mxlReleaseFlowReader(inst, r);
            return finish("not a discrete flow");
        }
        mxlRational rate = cfgInfo.common.grainRate;
        mxlFlowRuntimeInfo rt{};
        mxlFlowReaderGetRuntimeInfo(r, &rt);
        uint64_t i = rt.headIndex == MXL_UNDEFINED_INDEX ? mxlGetCurrentIndex(&rate) : rt.headIndex;
        mxlGrainInfo gi{};
        uint8_t* p = nullptr;
        // The grain size from a grain that has at least one line.
        if (mxlFlowReaderGetGrainSlice(r, i, 1, 500'000'000, &gi, &p) != MXL_STATUS_OK)
        {
            mxlReleaseFlowReader(inst, r);
            return finish("no grain");
        }
        uint64_t grainSize = gi.grainSize;

        // The ring: --slots, or deeper when a reader asks for more ({"slots": N}).
        uint32_t wanted = 0;
        mxlGpuWantedSlots(j.domain.c_str(), j.flow.c_str(), j.gpu->uuid, &wanted);
        uint32_t slots = std::max(o.slots, wanted);
        mxlGpuWriterConfig cfg{};
        uint64_t base = 0;
        mxlGpuCudaMemory mem = nullptr;
        mxlGpuStatus s = mxlGpuCudaAllocate(j.gpu->ordinal, grainSize, slots, &cfg, &base, &mem);
        if (s != MXL_GPU_OK)
        {
            mxlReleaseFlowReader(inst, r);
            return finish("allocate failed");
        }
        mxlGpuWriter w = nullptr;
        s = mxlGpuCreateWriter(j.domain.c_str(), j.flow.c_str(), &cfg, 0, &w);
        ::close(cfg.fd);
        if (s != MXL_GPU_OK)
        {
            mxlGpuCudaFree(mem);
            mxlReleaseFlowReader(inst, r);
            return finish(s == MXL_GPU_ERR_LOCKED ? "another filler" : mxlGpuStatusName(s));
        }
        j.generation = mxlGpuWriterGeneration(w);
        j.vram = cfg.allocSize;
        std::string upload = o.upload;
        HostReg reg;
        void* staging = nullptr;
        CU(cuMemAllocHost)(&staging, grainSize);
        j.mode = upload;
        emit("\"ev\":\"copy-start\",\"domain\":\"%s\",\"flow\":\"%s\",\"gpu\":\"%s\",\"generation\":%llu,\"grain_bytes\":%llu,\"slots\":%u,"
             "\"vram_bytes\":%llu",
            j.domain.c_str(), j.flow.c_str(), j.gpu->uuid8.c_str(), (unsigned long long)j.generation.load(), (unsigned long long)grainSize, slots,
            (unsigned long long)cfg.allocSize);
        uint64_t nextWantCheck = mxlgpu::taiNow() + 500'000'000;

        char const* why = "stopped";
        while (!j.stop && !g_stop)
        {
            uint32_t done = 0, total = 0;
            uint64_t gsize = 0, off = 0;
            bool abandon = false;
            mxlStatus ms = MXL_STATUS_OK;
            CUresult cr = CUDA_SUCCESS;
            // Upload the lines as the writer commits them.
            while (!j.stop && !g_stop)
            {
                uint16_t want = static_cast<uint16_t>(total ? std::min<uint32_t>(total, done + 1) : 1);
                ms = mxlFlowReaderGetGrainSlice(r, i, want, 50'000'000, &gi, &p);
                if (ms == MXL_STATUS_OK)
                {
                    if (!total)
                    {
                        total = gi.totalSlices ? gi.totalSlices : 1;
                        gsize = std::min<uint64_t>(gi.grainSize, grainSize);
                        mxlGpuWriterBeginGrain(w, i, &off);
                        if (upload == "register" && !reg.ensure(p, gi.grainSize))
                        {
                            emit("\"ev\":\"register-failed\",\"err\":\"%s\",\"fallback\":\"staging\"", reg.error.c_str());
                            upload = "staging";
                            j.mode = upload;
                        }
                    }
                    uint32_t v = std::min<uint32_t>(gi.validSlices, total);
                    if (v > done)
                    {
                        uint64_t slice = gsize / total;
                        uint64_t from = done * slice, to = (v >= total) ? gsize : v * slice;
                        uint8_t const* src = p + from;
                        if (upload == "staging")
                        {
                            std::memcpy(static_cast<uint8_t*>(staging) + from, src, to - from);
                            src = static_cast<uint8_t*>(staging) + from;
                        }
                        cr = CU(cuMemcpyHtoDAsync)(base + off + from, src, to - from, st);
                        if (cr != CUDA_SUCCESS)
                        {
                            break;
                        }
                        done = v;
                    }
                    if (done >= total)
                    {
                        break;
                    }
                }
                else if (ms == MXL_ERR_OUT_OF_RANGE_TOO_EARLY || ms == MXL_ERR_TIMEOUT)
                {
                    mxlGpuWriterHeartbeat(w);
                    mxlFlowReaderGetRuntimeInfo(r, &rt);
                    if (rt.headIndex != MXL_UNDEFINED_INDEX && rt.headIndex > i)
                    {
                        abandon = true; // the writer moved on without finishing grain i
                        break;
                    }
                }
                else
                {
                    break;
                }
            }
            if (cr != CUDA_SUCCESS)
            {
                emit("\"ev\":\"upload-error\",\"flow\":\"%s\",\"err\":\"%s\"", j.flow.c_str(), cu::err(cr).c_str());
                why = "upload error";
                break;
            }
            if (ms == MXL_ERR_OUT_OF_RANGE_TOO_LATE)
            {
                mxlFlowReaderGetRuntimeInfo(r, &rt);
                ++j.late;
                i = rt.headIndex;
                continue;
            }
            if (ms == MXL_ERR_FLOW_INVALID || ms == MXL_ERR_FLOW_NOT_FOUND || ms == MXL_ERR_INVALID_FLOW_READER)
            {
                why = "flow gone";
                break;
            }
            if (!abandon && total && done >= total)
            {
                cr = CU(cuStreamSynchronize)(st);
                mxlGrainInfo again{};
                uint8_t* p2 = nullptr;
                if (cr != CUDA_SUCCESS)
                {
                    why = "upload error";
                    break;
                }
                // MXL's host reader contract: the grain must still be there after the copy.
                if (mxlFlowReaderGetGrainNonBlocking(r, i, &again, &p2) != MXL_STATUS_OK || again.index != i)
                {
                    ++j.overrun;
                }
                else if (again.flags & MXL_GRAIN_FLAG_INVALID)
                {
                    ++j.invalid;
                }
                else
                {
                    mxlGpuWriterCommitGrain(w, i);
                    ++j.uploads;
                    uint64_t end = mxlIndexToTimestamp(&rate, i + 1), t = mxlgpu::taiNow();
                    std::lock_guard<std::mutex> l(j.mu);
                    j.tail.v.push_back(t > end ? t - end : 0);
                }
            }
            else if (abandon)
            {
                ++j.abandoned;
            }
            if (!j.stop)
            {
                ++i;
            }
            mxlGpuWriterHeartbeat(w);
            // A reader that needs a deeper ring: start again with one (a new generation).
            if (uint64_t t = mxlgpu::taiNow(); t >= nextWantCheck)
            {
                nextWantCheck = t + 500'000'000;
                uint32_t now = 0;
                mxlGpuWriterWantedSlots(w, &now);
                if (now > slots)
                {
                    emit("\"ev\":\"copy-grow\",\"flow\":\"%s\",\"gpu\":\"%s\",\"slots\":%u,\"wanted\":%u", j.flow.c_str(), j.gpu->uuid8.c_str(),
                        slots, now);
                    why = nullptr;
                    break;
                }
            }
        }
        mxlGpuReleaseWriter(w);
        CU(cuStreamSynchronize)(st);
        reg.release(); // before the reader unmaps the grains
        CU(cuMemFreeHost)(staging);
        mxlGpuCudaFree(mem); // readers keep their imports alive
        mxlReleaseFlowReader(inst, r);
        CU(cuStreamDestroy)(st);
        finish(why); // why == nullptr: grown, the main loop starts the copy again at once
    }

    std::vector<std::string> listDir(std::string const& d, bool dirsOnly)
    {
        std::vector<std::string> out;
        if (DIR* h = ::opendir(d.c_str()))
        {
            while (auto* e = ::readdir(h))
            {
                if (e->d_name[0] == '.' && (e->d_name[1] == 0 || (e->d_name[1] == '.' && e->d_name[2] == 0)))
                {
                    continue;
                }
                if (dirsOnly && e->d_type != DT_DIR && e->d_type != DT_UNKNOWN)
                {
                    continue;
                }
                out.emplace_back(e->d_name);
            }
            ::closedir(h);
        }
        return out;
    }

    bool exists(std::string const& p)
    {
        struct stat st{};
        return ::stat(p.c_str(), &st) == 0;
    }
}

int main(int argc, char** argv)
{
    Options o;
    for (int k = 1; k < argc; ++k)
    {
        std::string a = argv[k];
        auto next = [&]() -> std::string { return k + 1 < argc ? argv[++k] : ""; };
        if (a == "--root") o.root = next();
        else if (a == "--domain") o.domains.push_back(next());
        else if (a == "--slots") o.slots = static_cast<uint32_t>(std::stoul(next()));
        else if (a == "--grace-ms") o.graceNs = std::stoull(next()) * 1'000'000ull;
        else if (a == "--poll-ms") o.pollNs = std::stoull(next()) * 1'000'000ull;
        else if (a == "--stats-s") o.statsNs = std::stoull(next()) * 1'000'000'000ull;
        else if (a == "--gc-after-s") o.gcAfterNs = std::stoull(next()) * 1'000'000'000ull;
        else if (a == "--upload") o.upload = next();
        else if (a == "--version")
        {
            std::printf("mxl-gpu-agent %s\n", MXL_GPU_AGENT_VERSION);
            return 0;
        }
        else
        {
            std::fprintf(stderr,
                "usage: mxl-gpu-agent [--root DIR | --domain DIR ...] [--slots N] [--grace-ms MS] [--poll-ms MS] [--stats-s S]\n"
                "                     [--gc-after-s S] [--upload register|staging] [--version]\n");
            return 64;
        }
    }
    if (o.slots < 2 || o.slots > mxlgpu::MAX_SLOTS || (o.upload != "register" && o.upload != "staging"))
    {
        std::fprintf(stderr, "invalid --slots or --upload\n");
        return 78;
    }
    for (char const* e : {"MXL_GPU_AGENT_ROOT"})
    {
        if (char const* v = std::getenv(e); v && *v && o.domains.empty())
        {
            o.root = v;
        }
    }
    std::signal(SIGINT, [](int) { g_stop = 1; });
    std::signal(SIGTERM, [](int) { g_stop = 1; });
    ::umask(0002);

    cu::load();
    if (CU(cuInit)(0) != CUDA_SUCCESS)
    {
        emit("\"ev\":\"fatal\",\"what\":\"cuInit\"");
        return 75;
    }
    int n = 0;
    CU(cuDeviceGetCount)(&n);
    std::vector<Gpu> gpus;
    for (int k = 0; k < n; ++k)
    {
        Gpu g{};
        g.ordinal = k;
        CUdevice dev{};
        CU(cuDeviceGet)(&dev, k);
        // Block on GPU work instead of spinning: one upload thread per copy
        // otherwise burns a core while PCIe is busy. (Before the context exists.)
        CU(cuDevicePrimaryCtxSetFlags)(dev, CU_CTX_SCHED_BLOCKING_SYNC);
        if (mxlGpuCudaUuid(k, g.uuid) != MXL_GPU_OK || CU(cuDevicePrimaryCtxRetain)(&g.ctx, dev) != CUDA_SUCCESS)
        {
            continue;
        }
        g.uuid8 = mxlgpu::hex(g.uuid, 4);
        int ro = 0;
        CU(cuDeviceGetAttribute)(&ro, CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED, dev);
        emit("\"ev\":\"gpu\",\"ordinal\":%d,\"uuid\":\"%s\",\"read_only_register\":%d", k, mxlgpu::hex(g.uuid, 16).c_str(), ro);
        gpus.push_back(g);
    }
    if (gpus.empty())
    {
        emit("\"ev\":\"fatal\",\"what\":\"no GPU\"");
        return 75;
    }
    emit("\"ev\":\"start\",\"version\":\"%s\",\"root\":\"%s\",\"domains\":%zu,\"slots\":%u", MXL_GPU_AGENT_VERSION, o.root.c_str(), o.domains.size(), o.slots);

    std::map<std::string, mxlInstance> instances;
    std::map<std::string, std::unique_ptr<Job>> jobs; // key: copy directory
    std::map<std::string, uint64_t> missingSince;     // flow directories without a flow
    uint64_t nextStats = mxlgpu::taiNow() + o.statsNs;
    while (!g_stop)
    {
        uint64_t t = mxlgpu::taiNow();
        std::vector<std::string> domains = o.domains;
        if (domains.empty())
        {
            domains.push_back(o.root);
            for (auto const& d : listDir(o.root, true))
            {
                if (d != ".mxl-gpu")
                {
                    domains.push_back(o.root + "/" + d);
                }
            }
        }
        std::set<std::string> seen;
        for (auto const& domain : domains)
        {
            std::string base = domain + "/.mxl-gpu";
            if (!exists(base))
            {
                continue;
            }
            for (auto const& flow : listDir(base, true))
            {
                if (!mxlgpu::validFlowId(flow.c_str()))
                {
                    continue;
                }
                bool flowThere = exists(domain + "/" + flow + ".mxl-flow");
                for (auto const& g : gpus)
                {
                    std::string dir = base + "/" + flow + "/g-" + g.uuid8;
                    if (!exists(dir))
                    {
                        continue;
                    }
                    seen.insert(dir);
                    bool readers = !mxlgpu::lockFree(dir + "/demand", LOCK_EX);
                    bool native = !mxlgpu::lockFree(dir + "/native", LOCK_SH);
                    auto it = jobs.find(dir);
                    if (it != jobs.end())
                    {
                        Job& j = *it->second;
                        if (readers)
                        {
                            j.lastReaders = t;
                        }
                        char const* why = native ? "native writer" : !flowThere ? "flow gone" : (t - j.lastReaders > o.graceNs) ? "no readers" : nullptr;
                        if (why && !j.stop)
                        {
                            emit("\"ev\":\"copy-stopping\",\"flow\":\"%s\",\"gpu\":\"%s\",\"why\":\"%s\"", flow.c_str(), g.uuid8.c_str(), why);
                            j.stop = true;
                        }
                        continue;
                    }
                    if (!readers || native || !flowThere || !mxlgpu::lockFree(dir + "/fill", LOCK_EX))
                    {
                        // Clean up after flows that are gone, once nobody holds anything.
                        if (!flowThere && !readers && !native && mxlgpu::lockFree(dir + "/fill", LOCK_EX))
                        {
                            auto [ms, fresh] = missingSince.emplace(dir, t);
                            if (!fresh && t - ms->second > o.gcAfterNs)
                            {
                                for (char const* f : {"demand", "fill", "native", "ring", "sock"})
                                {
                                    ::unlink((dir + "/" + f).c_str());
                                }
                                ::rmdir(dir.c_str());
                                ::rmdir((base + "/" + flow).c_str()); // only when empty
                                missingSince.erase(dir);
                                emit("\"ev\":\"cleaned\",\"dir\":\"%s\"", dir.c_str());
                            }
                        }
                        else
                        {
                            missingSince.erase(dir);
                        }
                        continue;
                    }
                    missingSince.erase(dir);
                    mxlInstance& inst = instances[domain];
                    if (!inst)
                    {
                        inst = mxlCreateInstance(domain.c_str(), "");
                        if (!inst)
                        {
                            continue;
                        }
                    }
                    auto j = std::make_unique<Job>();
                    j->domain = domain;
                    j->flow = flow;
                    j->dir = dir;
                    j->gpu = &g;
                    j->lastReaders = t;
                    Job* jp = j.get();
                    mxlInstance ip = inst;
                    j->thr = std::thread([jp, ip, &o] { runJob(*jp, ip, o); });
                    jobs[dir] = std::move(j);
                }
            }
        }
        for (auto it = jobs.begin(); it != jobs.end();)
        {
            if (!seen.count(it->first) && !it->second->stop)
            {
                it->second->stop = true; // its directory went away
            }
            if (it->second->done)
            {
                it->second->thr.join();
                it = jobs.erase(it);
            }
            else
            {
                ++it;
            }
        }
        if (t >= nextStats)
        {
            nextStats = t + o.statsNs;
            std::string js;
            uint64_t vram = 0;
            for (auto& [d, j] : jobs)
            {
                double p50, p99;
                {
                    std::lock_guard<std::mutex> l(j->mu);
                    p50 = j->tail.pct(0.5);
                    p99 = j->tail.pct(0.99);
                    j->tail.v.clear();
                }
                vram += j->vram;
                char b[1024];
                std::snprintf(b, sizeof(b),
                    "%s{\"domain\":\"%s\",\"flow\":\"%s\",\"gpu\":\"%s\",\"uploads\":%llu,\"invalid\":%llu,\"late\":%llu,\"overrun\":%llu,"
                    "\"abandoned\":%llu,\"tail_p50_ms\":%.3f,\"tail_p99_ms\":%.3f,\"mode\":\"%s\",\"generation\":%llu}",
                    js.empty() ? "" : ",", j->domain.c_str(), j->flow.c_str(), j->gpu->uuid8.c_str(), (unsigned long long)j->uploads.exchange(0),
                    (unsigned long long)j->invalid.exchange(0), (unsigned long long)j->late.exchange(0), (unsigned long long)j->overrun.exchange(0),
                    (unsigned long long)j->abandoned.exchange(0), p50, p99, j->mode.c_str(), (unsigned long long)j->generation.load());
                js += b;
            }
            emit("\"copies\":[%s],\"vram_bytes\":%llu", js.c_str(), (unsigned long long)vram);
        }
        ::usleep(static_cast<useconds_t>(o.pollNs / 1000));
    }
    for (auto& [d, j] : jobs)
    {
        j->stop = true;
    }
    for (auto& [d, j] : jobs)
    {
        j->thr.join();
    }
    for (auto& [d, inst] : instances)
    {
        mxlDestroyInstance(inst);
    }
    emit("\"ev\":\"stop\"");
    return 0;
}

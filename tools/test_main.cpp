// SPDX-License-Identifier: MIT
// mxl-gpu-test: writers and verifying readers on libmxl-gpu's public API,
// for soak and latency tests (tests/soak.py, tests/latency.py).
//
//   mxl-gpu-test host-writer --domain D --flow ID [--width 1920 --height 1080 --rate 50 --commit-batches 1]
//                            [--gpu-upload ORDINAL --slots 8]: also a native GPU writer that uploads each
//                            chunk as it is written and commits the GPU grain before the host grain (0.3)
//   mxl-gpu-test gpu-writer  --domain D --flow ID [--gpu 0] [--host on-demand|always|never] [--slots 8]
//   mxl-gpu-test gpu-reader  --domain D --flow ID [--gpu 0] [--offset 1] [--hold-us 0] [--fallback on] [--verify tag|host] [--slots N]
//                            --verify host: compare each GPU-copy grain byte for byte with the host grain
//                            of the same index (for writers whose content is not the test pattern)
//   mxl-gpu-test host-reader --domain D --flow ID [--offset 1]
//
// Grain i is filled with one 32-bit tag derived from i, so a stale, torn or
// misplaced frame fails the check. One JSON line per second and per event.
#include "cu_dyn.hpp"
#include "internal.hpp"

#include <mxl/flow.h>
#include <mxl/mxl.h>
#include <mxl/time.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdarg>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
    volatile sig_atomic_t g_stop = 0;
    std::string g_name, g_role;

    void emit(char const* fmt, ...)
    {
        char body[4096];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(body, sizeof(body), fmt, ap);
        va_end(ap);
        timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        std::printf("{\"t\":%.3f,\"name\":\"%s\",\"role\":\"%s\",%s}\n", ts.tv_sec + ts.tv_nsec / 1e9, g_name.c_str(), g_role.c_str(), body);
        std::fflush(stdout);
    }

    struct Args
    {
        std::map<std::string, std::string> kv;
        Args(int argc, char** argv)
        {
            for (int k = 2; k < argc; ++k)
            {
                std::string a = argv[k];
                if (a.rfind("--", 0) == 0)
                {
                    kv[a.substr(2)] = (k + 1 < argc && std::string(argv[k + 1]).rfind("--", 0) != 0) ? argv[++k] : "1";
                }
            }
        }
        std::string s(std::string const& k, std::string const& d = "") const
        {
            auto it = kv.find(k);
            return it == kv.end() ? d : it->second;
        }
        long i(std::string const& k, long d) const { return kv.count(k) ? std::stol(kv.at(k)) : d; }
        bool has(std::string const& k) const { return kv.count(k) > 0; }
    };

    uint32_t tagOf(uint64_t i)
    {
        uint32_t t = static_cast<uint32_t>(i * 2654435761ull) ^ 0x5bd1e995u;
        return t ? t : 1;
    }

    uint64_t verify(uint32_t const* p, size_t words, uint64_t i, uint32_t& found)
    {
        uint32_t want = tagOf(i);
        uint64_t bad = 0;
        for (size_t k = 0; k < words; ++k)
        {
            if (p[k] != want && !bad++)
            {
                found = p[k];
            }
        }
        return bad;
    }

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

    mxlInstance instance(std::string const& d)
    {
        mxlgpu::mkdirs(d);
        mxlInstance inst = mxlCreateInstance(d.c_str(), "");
        if (!inst)
        {
            emit("\"ev\":\"fatal\",\"what\":\"mxlCreateInstance\"");
            std::exit(75);
        }
        return inst;
    }

    std::string flowDef(Args const& a)
    {
        int w = static_cast<int>(a.i("width", 1920)), h = static_cast<int>(a.i("height", 1080));
        char buf[2048];
        std::snprintf(buf, sizeof(buf),
            R"({"description":"%s","id":"%s","tags":{"urn:x-nmos:tag:grouphint/v1.0":["mxl-gpu-test:Video"]},)"
            R"("format":"urn:x-nmos:format:video","label":"%s","parents":[],"media_type":"video/v210",)"
            R"("grain_rate":{"numerator":%ld,"denominator":1},"frame_width":%d,"frame_height":%d,)"
            R"("interlace_mode":"progressive","colorspace":"BT709","components":[)"
            R"({"name":"Y","width":%d,"height":%d,"bit_depth":10},{"name":"Cb","width":%d,"height":%d,"bit_depth":10},)"
            R"({"name":"Cr","width":%d,"height":%d,"bit_depth":10}]})",
            g_name.c_str(), a.s("flow").c_str(), g_name.c_str(), a.i("rate", 50), w, h, w, h, w / 2, h, w / 2, h);
        return buf;
    }

    mxlFlowWriter writer(mxlInstance inst, Args const& a, mxlFlowConfigInfo& cfg)
    {
        mxlFlowWriter w = nullptr;
        bool created = false;
        if (mxlCreateFlowWriter(inst, flowDef(a).c_str(), nullptr, &w, &cfg, &created) != MXL_STATUS_OK)
        {
            emit("\"ev\":\"fatal\",\"what\":\"mxlCreateFlowWriter\"");
            std::exit(75);
        }
        return w;
    }

    mxlFlowReader reader(mxlInstance inst, std::string const& flow)
    {
        for (;;)
        {
            mxlFlowReader r = nullptr;
            if (mxlCreateFlowReader(inst, flow.c_str(), "", &r) == MXL_STATUS_OK)
            {
                return r;
            }
            if (g_stop)
            {
                std::exit(0);
            }
            mxlSleepForNs(100'000'000);
        }
    }

    struct Gpu
    {
        int ordinal = 0;
        CUcontext ctx{};
        CUstream st{};
        uint8_t uuid[16]{};
        void open(int ord)
        {
            cu::load();
            CK(CU(cuInit)(0));
            ordinal = ord;
            CUdevice dev{};
            CK(CU(cuDeviceGet)(&dev, ord));
            CK(CU(cuDevicePrimaryCtxRetain)(&ctx, dev));
            CK(CU(cuCtxSetCurrent)(ctx));
            CK(CU(cuStreamCreate)(&st, CU_STREAM_NON_BLOCKING));
            if (mxlGpuCudaUuid(ord, uuid) != MXL_GPU_OK)
            {
                std::exit(75);
            }
        }
    };

    // ===================================================================
    int hostWriter(Args const& a)
    {
        mxlInstance inst = instance(a.s("domain"));
        mxlFlowConfigInfo cfg{};
        mxlFlowWriter w = writer(inst, a, cfg);
        mxlRational rate = cfg.common.grainRate;
        // Like a capture card: lines arrive over the frame period (16 chunks);
        // --commit-batches N > 1 also commits partial grains N times per frame.
        constexpr int CHUNKS = 16;
        int batches = static_cast<int>(std::clamp<long>(a.i("commit-batches", 1), 1, CHUNKS));
        uint64_t i = mxlGetCurrentIndex(&rate) + 1, written = 0;
        uint64_t next = mxlgpu::taiNow() + 1'000'000'000;
        // --gpu-upload: upload in the writer (native copy, in step with the host grain).
        mxlGpuWriter gw = nullptr;
        mxlGpuCudaUploader up = nullptr;
        mxlGpuCudaMemory mem = nullptr;
        uint64_t base = 0, upNs = 0, upMax = 0;
        if (a.has("gpu-upload"))
        {
            int ord = static_cast<int>(a.i("gpu-upload", 0));
            uint32_t slots = static_cast<uint32_t>(a.i("slots", 8));
            mxlGrainInfo probe{};
            uint8_t* pp = nullptr;
            uint64_t gsz = 0;
            if (mxlFlowWriterOpenGrain(w, i - 1, &probe, &pp) == MXL_STATUS_OK)
            {
                gsz = probe.grainSize;
                mxlFlowWriterCancelGrain(w);
            }
            mxlGpuWriterConfig gcfg{};
            if (gsz == 0 || mxlGpuCudaAllocate(ord, gsz, slots, &gcfg, &base, &mem) != MXL_GPU_OK ||
                mxlGpuCudaCreateUploader(ord, &up) != MXL_GPU_OK)
            {
                emit("\"ev\":\"fatal\",\"what\":\"gpu-upload setup\"");
                return 75;
            }
            gcfg.flags = MXL_GPU_WRITER_NATIVE;
            mxlGpuStatus s = mxlGpuCreateWriter(a.s("domain").c_str(), a.s("flow").c_str(), &gcfg, 5'000'000'000ull, &gw);
            ::close(gcfg.fd);
            if (s != MXL_GPU_OK)
            {
                emit("\"ev\":\"fatal\",\"what\":\"mxlGpuCreateWriter\",\"status\":\"%s\"", mxlGpuStatusName(s));
                return 75;
            }
        }
        while (!g_stop)
        {
            uint64_t t0 = mxlIndexToTimestamp(&rate, i), t1 = mxlIndexToTimestamp(&rate, i + 1);
            mxlSleepUntil(t0);
            mxlGrainInfo gi{};
            uint8_t* p = nullptr;
            uint64_t slotOff = 0;
            if (gw)
            {
                mxlGpuWriterBeginGrain(gw, i, &slotOff);
            }
            if (mxlFlowWriterOpenGrain(w, i, &gi, &p) == MXL_STATUS_OK)
            {
                if (gw)
                {
                    mxlGpuCudaRegisterHost(up, p, gi.grainSize); // once per grain buffer; uploaded in chunks below
                }
                uint32_t total = gi.totalSlices;
                uint64_t slice = gi.grainSize / total;
                uint32_t* words = reinterpret_cast<uint32_t*>(p);
                gi.flags = 0;
                for (int k = 0; k < CHUNKS && !g_stop; ++k)
                {
                    uint32_t from = static_cast<uint32_t>(uint64_t(total) * k / CHUNKS), to = static_cast<uint32_t>(uint64_t(total) * (k + 1) / CHUNKS);
                    mxlSleepUntil(t0 + (t1 - t0) * (k + 1) / CHUNKS);
                    bool last = k == CHUNKS - 1;
                    std::fill(words + from * slice / 4, words + (last ? gi.grainSize : to * slice) / 4, tagOf(i));
                    if (gw)
                    {
                        uint64_t lo = from * slice, hi = last ? gi.grainSize : to * slice;
                        uint64_t u0 = mxlgpu::taiNow();
                        if (mxlGpuStatus us = mxlGpuCudaUpload(up, base + slotOff + lo, p + lo, hi - lo); us != MXL_GPU_OK)
                        {
                            emit("\"ev\":\"upload-failed\",\"index\":%llu,\"status\":\"%s\"", (unsigned long long)i, mxlGpuStatusName(us));
                        }
                        uint64_t d = mxlgpu::taiNow() - u0;
                        upNs += d;
                        upMax = std::max(upMax, d);
                        if (last && a.has("check") && i % 50 == 0)
                        {
                            cu::load();
                            uint32_t back[4]{};
                            CUresult cr = CU(cuMemcpyDtoH)(back, base + slotOff + 4096, sizeof(back));
                            emit("\"ev\":\"check\",\"index\":%llu,\"cr\":%d,\"gpu\":%u,\"host\":%u,\"tag\":%u,\"slotOff\":%llu,\"base\":%llu",
                                (unsigned long long)i, (int)cr, back[0], words[1024], tagOf(i), (unsigned long long)slotOff, (unsigned long long)base);
                        }
                        if (last)
                        {
                            mxlGpuWriterCommitGrain(gw, i); // before the host grain: in step
                        }
                    }
                    if (last || (batches > 1 && (k + 1) % (CHUNKS / batches) == 0))
                    {
                        gi.validSlices = static_cast<uint16_t>(last ? total : to);
                        mxlFlowWriterCommitGrain(w, &gi);
                    }
                }
                ++written;
            }
            ++i;
            uint64_t cur = mxlGetCurrentIndex(&rate);
            if (cur > i + 2)
            {
                i = cur;
            }
            if (mxlgpu::taiNow() >= next)
            {
                next += 1'000'000'000;
                emit("\"written\":%llu,\"upload_ms\":%.3f,\"upload_chunk_max_ms\":%.3f", (unsigned long long)written,
                    written ? upNs / 1e6 / written : 0.0, upMax / 1e6);
                written = 0;
                upNs = upMax = 0;
            }
            if (gw)
            {
                mxlGpuWriterHeartbeat(gw);
            }
        }
        if (gw)
        {
            mxlGpuReleaseWriter(gw);
            mxlGpuCudaReleaseUploader(up);
            mxlGpuCudaFree(mem);
        }
        mxlReleaseFlowWriter(inst, w);
        mxlDestroyInstance(inst);
        return 0;
    }

    // ===================================================================
    int gpuWriter(Args const& a)
    {
        Gpu gpu;
        gpu.open(static_cast<int>(a.i("gpu", 0)));
        std::string domain = a.s("domain"), flow = a.s("flow"), hostMode = a.s("host", "on-demand");
        uint64_t windowNs = a.i("demand-window-ms", 100) * 1'000'000ull;
        mxlInstance inst = instance(domain);
        mxlFlowConfigInfo cfg{};
        mxlFlowWriter w = writer(inst, a, cfg);
        mxlRational rate = cfg.common.grainRate;
        uint64_t i = mxlGetCurrentIndex(&rate);
        mxlGrainInfo gi{};
        uint8_t* p = nullptr;
        mxlFlowWriterOpenGrain(w, i, &gi, &p);
        mxlFlowWriterCancelGrain(w);
        uint64_t grainSize = gi.grainSize;

        uint64_t base = 0;
        mxlGpuCudaMemory mem = nullptr;
        mxlGpuWriter gw = nullptr;
        uint32_t slots = 0;
        // (Re)allocates the ring with --slots or what readers ask for, and becomes its filler.
        auto open = [&]() -> bool {
            if (gw)
            {
                mxlGpuReleaseWriter(gw);
                gw = nullptr;
            }
            if (mem)
            {
                mxlGpuCudaFree(mem);
                mem = nullptr;
            }
            uint32_t wanted = 0;
            mxlGpuWantedSlots(domain.c_str(), flow.c_str(), gpu.uuid, &wanted);
            slots = std::max<uint32_t>(static_cast<uint32_t>(a.i("slots", 8)), wanted);
            mxlGpuWriterConfig gcfg{};
            if (mxlGpuCudaAllocate(gpu.ordinal, grainSize, slots, &gcfg, &base, &mem) != MXL_GPU_OK)
            {
                emit("\"ev\":\"fatal\",\"what\":\"allocate\"");
                return false;
            }
            gcfg.flags = MXL_GPU_WRITER_NATIVE;
            mxlGpuStatus s = mxlGpuCreateWriter(domain.c_str(), flow.c_str(), &gcfg, 5'000'000'000ull, &gw);
            ::close(gcfg.fd);
            if (s != MXL_GPU_OK)
            {
                emit("\"ev\":\"fatal\",\"what\":\"mxlGpuCreateWriter\",\"status\":\"%s\"", mxlGpuStatusName(s));
                return false;
            }
            return true;
        };
        if (!open())
        {
            return 70;
        }
        uint64_t nextWantCheck = mxlgpu::taiNow() + 500'000'000;
        mxlGpuHostDemand hd = nullptr;
        mxlGpuCreateHostDemandEx(inst, domain.c_str(), flow.c_str(), &hd);
        emit("\"ev\":\"filling\",\"generation\":%llu,\"slots\":%u", (unsigned long long)mxlGpuWriterGeneration(gw), slots);
        std::unordered_map<uint8_t*, bool> reg;
        uint64_t pub = 0, hostValid = 0, hostInvalid = 0;
        bool lastDemand = false;
        uint64_t next = mxlgpu::taiNow() + 1'000'000'000;
        while (!g_stop)
        {
            mxlSleepUntil(mxlIndexToTimestamp(&rate, i + 1));
            if (uint64_t t = mxlgpu::taiNow(); t >= nextWantCheck)
            {
                nextWantCheck = t + 500'000'000;
                uint32_t wanted = 0;
                mxlGpuWriterWantedSlots(gw, &wanted);
                if (wanted > slots)
                {
                    uint32_t was = slots;
                    if (!open())
                    {
                        return 70;
                    }
                    emit("\"ev\":\"grown\",\"slots\":%u,\"was\":%u,\"generation\":%llu", slots, was,
                        (unsigned long long)mxlGpuWriterGeneration(gw));
                }
            }
            uint64_t off = 0;
            mxlGpuWriterBeginGrain(gw, i, &off);
            CU(cuMemsetD32Async)(base + off, tagOf(i), grainSize / 4, gpu.st);
            if (CU(cuStreamSynchronize)(gpu.st) != CUDA_SUCCESS)
            {
                emit("\"ev\":\"fatal\",\"what\":\"draw\"");
                return 70;
            }
            mxlGpuWriterCommitGrain(gw, i);
            ++pub;
            bool demand = hostMode == "always" || (hostMode == "on-demand" && mxlGpuHostWanted(hd, windowNs));
            if (demand != lastDemand)
            {
                emit("\"ev\":\"host-demand\",\"on\":%s,\"index\":%llu", demand ? "true" : "false", (unsigned long long)i);
                lastDemand = demand;
            }
            if (mxlFlowWriterOpenGrain(w, i, &gi, &p) == MXL_STATUS_OK)
            {
                if (demand)
                {
                    if (!reg.count(p))
                    {
                        reg[p] = CU(cuMemHostRegister)(p, (gi.grainSize + 4095) & ~uint64_t{4095}, 0) == CUDA_SUCCESS;
                    }
                    CU(cuMemcpyDtoHAsync)(p, base + off, gi.grainSize, gpu.st);
                    CU(cuStreamSynchronize)(gpu.st);
                    gi.flags = 0;
                    ++hostValid;
                }
                else
                {
                    gi.flags = MXL_GRAIN_FLAG_INVALID;
                    ++hostInvalid;
                }
                gi.validSlices = gi.totalSlices;
                mxlFlowWriterCommitGrain(w, &gi);
            }
            ++i;
            uint64_t cur = mxlGetCurrentIndex(&rate);
            if (cur > i + 2)
            {
                i = cur;
            }
            if (mxlgpu::taiNow() >= next)
            {
                next += 1'000'000'000;
                emit("\"published\":%llu,\"host_valid\":%llu,\"host_invalid\":%llu", (unsigned long long)pub, (unsigned long long)hostValid,
                    (unsigned long long)hostInvalid);
                pub = hostValid = hostInvalid = 0;
            }
        }
        mxlGpuReleaseWriter(gw);
        for (auto& [ptr, ok] : reg)
        {
            if (ok)
            {
                CU(cuMemHostUnregister)(ptr);
            }
        }
        mxlGpuReleaseHostDemand(hd);
        mxlGpuCudaFree(mem);
        mxlReleaseFlowWriter(inst, w);
        mxlDestroyInstance(inst);
        return 0;
    }

    // ===================================================================
    int gpuReader(Args const& a)
    {
        Gpu gpu;
        gpu.open(static_cast<int>(a.i("gpu", 0)));
        std::string domain = a.s("domain"), flow = a.s("flow");
        int offset = static_cast<int>(a.i("offset", 1));
        uint64_t holdNs = a.i("hold-us", 0) * 1000ull;
        bool fallback = a.s("fallback", "on") == "on";
        bool versusHost = a.s("verify", "tag") == "host";
        uint64_t hostSame = 0, hostDiff = 0, hostNone = 0;
        mxlGpuReader r = nullptr;
        std::string ropts = a.kv.count("slots") ? "{\"slots\": " + a.s("slots") + "}" : "";
        bool wantHost = false;
        int devStreak = 0;
        if (mxlGpuCreateReader(domain.c_str(), flow.c_str(), gpu.uuid, ropts.empty() ? nullptr : ropts.c_str(), &r) != MXL_GPU_OK)
        {
            emit("\"ev\":\"fatal\",\"what\":\"mxlGpuCreateReader\"");
            return 70;
        }
        mxlInstance inst = instance(domain);
        mxlFlowReader core = reader(inst, flow);
        mxlFlowConfigInfo cfg{};
        mxlFlowReaderGetConfigInfo(core, &cfg);
        mxlRational rate = cfg.common.grainRate;
        uint64_t period = mxlIndexToTimestamp(&rate, 1001) - mxlIndexToTimestamp(&rate, 1000);
        size_t maxSize = 32u << 20;
        CUdeviceptr priv{};
        CK(CU(cuMemAlloc)(&priv, maxSize));
        void* host = nullptr;
        CK(CU(cuMemAllocHost)(&host, maxSize));

        mxlGpuMemory mem{};
        mxlGpuCudaMemory imp = nullptr;
        uint64_t base = 0, generation = 0;
        bool attached = false;
        uint64_t devOk = 0, fbOk = 0, hostInvalid = 0, overrun = 0, tooLate = 0, missed = 0, corrupt = 0, imports = 0;
        Lat latEnd;
        uint64_t i = mxlGetCurrentIndex(&rate) - offset;
        uint64_t next = mxlgpu::taiNow() + 1'000'000'000;
        auto check = [&](uint64_t idx, uint64_t size) {
            CU(cuMemcpyDtoHAsync)(host, priv, size, gpu.st);
            CU(cuStreamSynchronize)(gpu.st);
            uint32_t found = 0;
            uint64_t bad = verify(static_cast<uint32_t*>(host), size / 4, idx, found);
            if (bad)
            {
                ++corrupt;
                emit("\"ev\":\"CORRUPT\",\"index\":%llu,\"bad_words\":%llu,\"found\":%u", (unsigned long long)idx, (unsigned long long)bad, found);
            }
            return bad == 0;
        };
        while (!g_stop)
        {
            uint64_t ts = mxlIndexToTimestamp(&rate, i);
            uint64_t deadline = ts + (offset + 1) * period;
            mxlSleepUntil(ts + offset * period);
            if (!attached && mxlGpuReaderGetMemory(r, &mem) == MXL_GPU_OK)
            {
                if (imp)
                {
                    mxlGpuCudaFree(imp);
                    imp = nullptr;
                }
                if (mxlGpuCudaImport(gpu.ordinal, &mem, &base, &imp) == MXL_GPU_OK)
                {
                    attached = true;
                    generation = mem.generation;
                    ++imports;
                    emit("\"ev\":\"import\",\"generation\":%llu", (unsigned long long)generation);
                }
            }
            bool ok = false;
            if (attached)
            {
                uint64_t off = 0, ready = 0, t = mxlgpu::taiNow();
                mxlGpuStatus s = mxlGpuReaderWaitGrain(r, generation, i, deadline > t ? deadline - t : 0, &off, &ready);
                if (s == MXL_GPU_OK)
                {
                    if (holdNs)
                    {
                        uint64_t half = (mem.grainSize / 2) & ~uint64_t{3};
                        CU(cuMemcpyDtoDAsync)(priv, base + off, half, gpu.st);
                        CU(cuStreamSynchronize)(gpu.st);
                        mxlSleepForNs(holdNs);
                        CU(cuMemcpyDtoDAsync)(priv + half, base + off + half, mem.grainSize - half, gpu.st);
                    }
                    else
                    {
                        CU(cuMemcpyDtoDAsync)(priv, base + off, mem.grainSize, gpu.st);
                    }
                    CU(cuStreamSynchronize)(gpu.st);
                    s = mxlGpuReaderCheckGrain(r, generation, i);
                    if (s == MXL_GPU_OK && versusHost)
                    {
                        // Byte for byte against the host grain of the same index.
                        CU(cuMemcpyDtoHAsync)(host, priv, mem.grainSize, gpu.st);
                        CU(cuStreamSynchronize)(gpu.st);
                        mxlGrainInfo hg{};
                        uint8_t* hp = nullptr;
                        if (mxlFlowReaderGetGrain(core, i, 2 * period, &hg, &hp) == MXL_STATUS_OK && !(hg.flags & MXL_GRAIN_FLAG_INVALID) &&
                            hg.grainSize == mem.grainSize)
                        {
                            bool same = std::memcmp(host, hp, hg.grainSize) == 0;
                            mxlGrainInfo again{};
                            uint8_t* p2 = nullptr;
                            bool still = mxlFlowReaderGetGrainNonBlocking(core, i, &again, &p2) == MXL_STATUS_OK && again.index == i;
                            if (still && !same)
                            {
                                ++hostDiff;
                                ++corrupt;
                                emit("\"ev\":\"DIFFERS\",\"index\":%llu", (unsigned long long)i);
                            }
                            else if (still)
                            {
                                ++hostSame;
                            }
                        }
                        else
                        {
                            ++hostNone;
                        }
                        ok = true;
                        ++devOk;
                        latEnd.v.push_back(ready > ts + period ? ready - ts - period : 0);
                    }
                    else if (s == MXL_GPU_OK)
                    {
                        if (check(i, mem.grainSize))
                        {
                            ok = true;
                            ++devOk;
                            latEnd.v.push_back(ready > ts + period ? ready - ts - period : 0);
                        }
                    }
                    else
                    {
                        ++overrun;
                    }
                }
                if (s == MXL_GPU_ERR_STALE)
                {
                    attached = false;
                }
                else if (s == MXL_GPU_ERR_TOO_LATE)
                {
                    ++tooLate;
                }
            }
            // Ask for the host payload while the GPU copy fails us; let go after 50 good grains.
            devStreak = ok ? devStreak + 1 : 0;
            if (!ok && fallback && !wantHost)
            {
                wantHost = true;
                mxlGpuReaderWantHost(r, true);
            }
            else if (wantHost && devStreak >= 50)
            {
                wantHost = false;
                mxlGpuReaderWantHost(r, false);
            }
            if (!ok && fallback)
            {
                mxlGrainInfo gi{};
                uint8_t* p = nullptr;
                uint64_t t = mxlgpu::taiNow();
                if (mxlFlowReaderGetGrain(core, i, deadline > t ? deadline - t : 0, &gi, &p) == MXL_STATUS_OK)
                {
                    if (gi.flags & MXL_GRAIN_FLAG_INVALID)
                    {
                        ++hostInvalid;
                    }
                    else
                    {
                        CU(cuMemcpyHtoDAsync)(priv, p, gi.grainSize, gpu.st);
                        CU(cuStreamSynchronize)(gpu.st);
                        mxlGrainInfo again{};
                        uint8_t* p2 = nullptr;
                        if (mxlFlowReaderGetGrainNonBlocking(core, i, &again, &p2) == MXL_STATUS_OK && again.index == i && check(i, gi.grainSize))
                        {
                            ok = true;
                            ++fbOk;
                        }
                    }
                }
            }
            if (!ok)
            {
                ++missed;
            }
            ++i;
            uint64_t cur = mxlGetCurrentIndex(&rate);
            if (cur > i + offset + 4)
            {
                i = cur - offset;
            }
            if (mxlgpu::taiNow() >= next)
            {
                next += 1'000'000'000;
                emit("\"dev_ok\":%llu,\"fb_ok\":%llu,\"host_invalid\":%llu,\"overrun\":%llu,\"too_late\":%llu,\"missed\":%llu,\"corrupt\":%llu,"
                     "\"end_p50_ms\":%.3f,\"end_p99_ms\":%.3f,\"generation\":%llu,\"imports\":%llu,\"host_same\":%llu,\"host_diff\":%llu,\"host_none\":%llu",
                    (unsigned long long)devOk, (unsigned long long)fbOk, (unsigned long long)hostInvalid, (unsigned long long)overrun,
                    (unsigned long long)tooLate, (unsigned long long)missed, (unsigned long long)corrupt, latEnd.pct(0.5), latEnd.pct(0.99),
                    (unsigned long long)generation, (unsigned long long)imports, (unsigned long long)hostSame, (unsigned long long)hostDiff,
                    (unsigned long long)hostNone);
                hostSame = hostDiff = hostNone = 0;
                devOk = fbOk = hostInvalid = overrun = tooLate = missed = corrupt = 0;
                latEnd.v.clear();
            }
        }
        if (imp)
        {
            mxlGpuCudaFree(imp);
        }
        mxlGpuReleaseReader(r);
        mxlReleaseFlowReader(inst, core);
        mxlDestroyInstance(inst);
        return 0;
    }

    // ===================================================================
    int hostReader(Args const& a)
    {
        std::string domain = a.s("domain"), flow = a.s("flow");
        int offset = static_cast<int>(a.i("offset", 1));
        mxlInstance inst = instance(domain);
        mxlFlowReader r = reader(inst, flow);
        mxlFlowConfigInfo cfg{};
        mxlFlowReaderGetConfigInfo(r, &cfg);
        mxlRational rate = cfg.common.grainRate;
        uint64_t period = mxlIndexToTimestamp(&rate, 1001) - mxlIndexToTimestamp(&rate, 1000);
        uint64_t valid = 0, invalid = 0, missed = 0, corrupt = 0, startInvalid = 0;
        bool seenValid = false;
        uint64_t i = mxlGetCurrentIndex(&rate) - offset;
        uint64_t next = mxlgpu::taiNow() + 1'000'000'000;
        while (!g_stop)
        {
            mxlSleepUntil(mxlIndexToTimestamp(&rate, i) + offset * period);
            mxlGrainInfo gi{};
            uint8_t* p = nullptr;
            if (mxlFlowReaderGetGrain(r, i, period, &gi, &p) == MXL_STATUS_OK)
            {
                if (gi.flags & MXL_GRAIN_FLAG_INVALID)
                {
                    ++invalid;
                    startInvalid += !seenValid;
                }
                else
                {
                    uint32_t found = 0;
                    uint64_t bad = verify(reinterpret_cast<uint32_t*>(p), gi.grainSize / 4, i, found);
                    mxlGrainInfo again{};
                    uint8_t* p2 = nullptr;
                    bool still = mxlFlowReaderGetGrainNonBlocking(r, i, &again, &p2) == MXL_STATUS_OK && again.index == i;
                    if (bad && still)
                    {
                        ++corrupt;
                        emit("\"ev\":\"CORRUPT\",\"index\":%llu,\"bad_words\":%llu", (unsigned long long)i, (unsigned long long)bad);
                    }
                    else if (!bad)
                    {
                        if (!seenValid)
                        {
                            seenValid = true;
                            emit("\"ev\":\"first-valid\",\"invalid_before\":%llu", (unsigned long long)startInvalid);
                        }
                        ++valid;
                    }
                }
            }
            else
            {
                ++missed;
            }
            ++i;
            uint64_t cur = mxlGetCurrentIndex(&rate);
            if (cur > i + offset + 4)
            {
                i = cur - offset;
            }
            if (mxlgpu::taiNow() >= next)
            {
                next += 1'000'000'000;
                emit("\"valid\":%llu,\"invalid\":%llu,\"missed\":%llu,\"corrupt\":%llu", (unsigned long long)valid, (unsigned long long)invalid,
                    (unsigned long long)missed, (unsigned long long)corrupt);
                valid = invalid = missed = corrupt = 0;
            }
        }
        mxlReleaseFlowReader(inst, r);
        mxlDestroyInstance(inst);
        return 0;
    }
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: mxl-gpu-test host-writer|gpu-writer|gpu-reader|host-reader --domain D --flow ID [...]\n");
        return 64;
    }
    std::string cmd = argv[1];
    Args a(argc, argv);
    g_role = cmd;
    g_name = a.s("name", cmd);
    std::signal(SIGINT, [](int) { g_stop = 1; });
    std::signal(SIGTERM, [](int) { g_stop = 1; });
    ::umask(0002);
    if (cmd == "host-writer") return hostWriter(a);
    if (cmd == "gpu-writer") return gpuWriter(a);
    if (cmd == "gpu-reader") return gpuReader(a);
    if (cmd == "host-reader") return hostReader(a);
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 64;
}

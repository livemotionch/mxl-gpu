# mxl-gpu

GPU copies of [MXL](https://github.com/dmf-mxl/mxl) flows, as an add-on next to
core MXL. Core libmxl is unchanged: every flow stays an ordinary host flow for
every MXL reader, writer and NMOS controller. A function that works on the GPU
can also read the flow's grains from VRAM, and a function that produces on the
GPU can hand its grains on in VRAM. Frames then cross PCIe once per GPU instead
of once per function, and a chain of GPU functions does not copy frames back to RAM.

| Part | What it does |
|---|---|
| `libmxl-gpu` (C API, [`include/mxl-gpu/gpu.h`](include/mxl-gpu/gpu.h)) | Readers and writers of GPU copies; CUDA VMM helpers. Loads libmxl and libcuda at run time, links neither |
| `mxl-gpu-agent` | One per host: fills the GPU copy of a host flow while readers want it (one upload per GPU, line by line as the writer commits), frees it after them |
| `mxl-gpu` (Rust crate, [`rust/mxl-gpu`](rust/mxl-gpu)) | Bindings to libmxl-gpu, loaded at run time |
| `mxl-gpu-test` | Writers and verifying readers for soak and latency tests |

The protocol (files, locks, ring, hand-over): [docs/protocol.md](docs/protocol.md).

## How it works

```
${domain}/.mxl-gpu/${flowId}/g-${uuid8}/
  demand   readers: shared flock        fill    the filler: exclusive flock
  native   a writer that produces this copy itself: exclusive flock (agents keep out)
  ring     shared state: generation, the grain index of each slot, futex, heartbeat
  sock     the filler hands out the VRAM as a file descriptor (SCM_RIGHTS)
```

- **Memory**: a CUDA VMM allocation exported as a POSIX fd, a ring of slots with
  the host payload's byte layout (slot = index % slotCount). CUDA imports it with
  `cuMemImportFromShareableHandle`, Vulkan with `VK_KHR_external_memory_fd`
  (`OPAQUE_FD`). The GPU is named by its UUID (CUDA's equals Vulkan's deviceUUID).
- **Readers** hold `demand` and never wait for the filler on their media thread
  (the library connects in the background). They wait for grain *i*, use the slot,
  and check after their GPU work that the slot still holds *i*.
- **Fillers** mark a slot before writing it and publish it after their GPU work
  completed. A new filler starts a new generation; readers import again.
- **Who fills**: a writer that produces on the GPU (`MXL_GPU_WRITER_NATIVE`), or
  `mxl-gpu-agent` for host writers (DeckLink, NDI, …).
- **Host payload on demand**: a native writer can write its host payload only while
  a core reader reads it (`mxlGpuHostWanted`: core MXL's `lastReadTime`); otherwise it
  commits the host grain marked `MXL_GRAIN_FLAG_INVALID`. A core reader that starts
  reading gets valid grains after one invalid one.
- **GPU-only sources** (0.2): a writer that decodes on the GPU writes only its GPU
  copy and its host grains on demand: while core readers read them, or while a GPU
  reader that fell back asks for them (`mxlGpuReaderWantHost`). A reader that cannot
  fall back to RAM history (a recorder) asks for a deeper ring (`{"slots": N}`);
  fillers size the ring to the largest request.
- **No NMOS**: one sender per flow as before; where the copy is read is the reader's
  own business.

## Measured (RTX 4000 Ada, PCIe 4.0 x8, 1080p50 v210)

From the reliability spike that preceded this repository:

- ~1 million grains checked word by word through kills, freezes and takeovers of
  fillers, killed readers and writers, and readers at the edge of the ring: no grain
  accepted by a reader was ever wrong (overruns are detected).
- From the end of a frame until it is in the GPU copy: 0.23 ms (HD) / 0.51 ms (UHD)
  p50 when the writer commits lines, 0.76 / 2.32 ms when it commits whole frames.
- Upload straight from libmxl's read-only mapping (`CU_MEMHOSTREGISTER_READ_ONLY`).
- A second agent takes over in 0.9 s; readers fall back to the host flow meanwhile.

## Build

```sh
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=/opt/mxl   # agent and tools need libmxl
cmake --build build && ctest --test-dir build               # protocol tests: no GPU needed
docker build -f docker/Dockerfile -t mxl-gpu-agent .        # libmxl at the platform pin, tests in the build
```

Run the agent (all GPUs, every domain below the MXL root):

```sh
docker run -d --runtime nvidia --gpus all --user 1000:1000 -v /Volumes/mxl:/Volumes/mxl \
  ghcr.io/livemotionch/mxl-gpu-agent:0.2.0
```

Options: `--root DIR` (default `/Volumes/mxl`, `$MXL_GPU_AGENT_ROOT`) or `--domain DIR …`,
`--slots 8`, `--grace-ms 1000`, `--poll-ms 50`, `--stats-s 10`, `--gc-after-s 60`,
`--upload register|staging`. Logs: one JSON object per line.

Soak and latency tests (in containers, on a host with a GPU): `tests/soak.py`,
`tests/analyze.py`.

## Using it

C/C++ (CUDA), a reader:

```c
mxlGpuReader r;  mxlGpuCreateReader(domain, flowId, gpuUuid, NULL, &r);
mxlGpuMemory m;  // when mxlGpuReaderGetMemory(r, &m) == MXL_GPU_OK:
mxlGpuCudaMemory imp; uint64_t base; mxlGpuCudaImport(ordinal, &m, &base, &imp);
// per grain:
uint64_t off;
if (mxlGpuReaderWaitGrain(r, m.generation, index, timeoutNs, &off, NULL) == MXL_GPU_OK) {
    /* use base + off on the GPU, synchronize */
    if (mxlGpuReaderCheckGrain(r, m.generation, index) == MXL_GPU_OK) { /* valid */ }
}   // MXL_GPU_ERR_STALE: get the memory again; otherwise read the host grain as before
```

A writer that produces on the GPU:

```c
mxlGpuWriterConfig c; uint64_t base; mxlGpuCudaMemory mem;
mxlGpuCudaAllocate(ordinal, grainSize, 8, &c, &base, &mem);
c.flags = MXL_GPU_WRITER_NATIVE;
mxlGpuWriter w; mxlGpuCreateWriter(domain, flowId, &c, 5000000000ull, &w); close(c.fd);
// per grain: mxlGpuWriterBeginGrain(w, i, &off); draw into base + off; synchronize;
//            mxlGpuWriterCommitGrain(w, i);
```

## Licence

MIT. `scripts/build-mxl.sh` is MIT as noted in it; `third_party/cuda/include/cuda.h`
is NVIDIA's header from the CUDA toolkit (its own licence).

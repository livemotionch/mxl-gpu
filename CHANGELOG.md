# Changelog

## 0.3.0

Writers upload their own frames; the agent is the fallback. A copy filled by the
agent is a cache that is always later than the host grain (the upload starts
after the commit, and queues behind the other copies' uploads), so a reader that
reads the grain just committed (a mixer at read offset 1) raced it every frame,
waited, missed and uploaded itself anyway. A writer that uploads before it
commits has its copy ready at the same time as the host grain.

- **`mxlGpuReaderIsNative`** (Rust `Reader::is_native`): whether the copy is the
  writer's own (`native` held). Probed on the reader's worker thread, cheap per grain.
- **Protocol §4 "in step"**: a native writer that also writes host grains
  publishes the GPU grain no later than the host grain. **§5.5**: readers without
  slack don't wait for an agent's copy.
- **Writer-side upload**: `mxlGpuCudaCreateUploader` / `mxlGpuCudaRegisterHost` / `mxlGpuCudaUpload` /
  `mxlGpuCudaReleaseUploader` — a stream per writer, host ranges registered once
  (read-only where supported), synchronous copy. For capture writers.
- The CUDA helpers make the primary context block on the GPU instead of spinning
  when they create it (as the agent does since 0.1.1).
- `mxl-gpu-test host-writer --gpu-upload ORDINAL [--slots N]`: a native writer
  that uploads each chunk as it is written and commits the GPU grain first; logs
  `upload_ms` per frame (`--check`: reads a word of the slot back every 50 grains).
  On lm-ob1-io1, 1080p50 v210 in 16 chunks: ~1.4 ms of uploads per frame spread over
  the frame, the GPU grain published 0.2 ms (p50) after the frame ends, read at
  offset 1 with no miss, identical to the host grain.
- Additions only: 0.2 readers and writers keep working with 0.3.

## 0.2.0

For sources that exist only on the GPU (a decoder writing its frames into its GPU
copy, host grains only on demand) and readers that cannot fall back to RAM history.

- **Ring depth on request.** `mxlGpuCreateReader(..., "{\"slots\": N}")`: a reader
  asks for a ring of at least N slots (≤ 64), e.g. a recorder 15 slots = 300 ms at
  50 Hz to ride out a GPU stall. `mxlGpuWriterWantedSlots` / `mxlGpuWantedSlots`:
  the largest request (requests of readers that are gone don't count). The agent
  allocates `max(--slots, wanted)` and re-creates a copy when a reader asks for
  more (event `copy-grow`; a new generation, readers import again).
- **Host demand of GPU readers.** `mxlGpuReaderWantHost(reader, true)`: a GPU reader
  that falls back to host grains says so; `mxlGpuCreateHostDemandEx(instance, domain,
  flow)` makes `mxlGpuHostWanted` true while any reader wants them (besides core
  MXL's `lastReadTime`), so a writer with host grains on demand writes them before
  the reader meets an empty one.
- `mxl-gpu-test`: `gpu-reader --slots N` (and wants the host payload while it falls
  back), `gpu-writer` grows its ring when readers ask for more.
- Rust: `Reader::want_host`, `Writer::wanted_slots`, `Api::wanted_slots`, `HostDemand::new_ex`.
- Readers look for new memory every 10 ms (was 50): a grown ring or a takeover is imported within a frame. Growing a running copy still costs its readers about 4 grains (the import); GPU-only writers should allocate what recorders ask for (16 slots) from the start.
- Protocol document §6. Additions only: 0.1 readers and writers keep working with 0.2.

## 0.1.1

- **mxl-gpu-agent blocks on the GPU instead of spinning** (`CU_CTX_SCHED_BLOCKING_SYNC`
  on each GPU's primary context before it is created). With 7 × 1080p50 copies on
  lm-ob1-io1 the agent took 245–270 % of a core in 0.1.0 (one upload thread per copy
  spinning in `cuStreamSynchronize` while PCIe was busy) and takes 4–8 % now; frames
  are also on the GPU sooner (p50 after the frame's end 8.4 → 5.5 ms with 7 flows
  uploaded at the same moment). `tests/agent-cpu.sh` measures it.
- The library is unchanged (functions built against 0.1.0 keep working).

## 0.1.0

- First release: libmxl-gpu (C API), mxl-gpu-agent, mxl-gpu-test, Rust bindings,
  protocol tests, soak and latency tests, image `ghcr.io/livemotionch/mxl-gpu-agent`.

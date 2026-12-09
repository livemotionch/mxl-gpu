# Changelog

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

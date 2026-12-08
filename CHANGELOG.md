# Changelog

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

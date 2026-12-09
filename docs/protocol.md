# mxl-gpu protocol, version 1 (library 0.3)

Everything a second implementation needs. libmxl-gpu is the reference.

## 1. Where

For a flow `F` in MXL domain `D` and a GPU with UUID `U` (16 bytes):

```
D/.mxl-gpu/F/g-<first 4 bytes of U, lower-case hex>/
```

Directories are created with mode 2775, files with 0664 (processes share a
group or a user, as for MXL). Nothing is written inside core MXL's
`D/F.mxl-flow/`. The Unix socket path must fit in 108 bytes.

| File | Who | Meaning |
|---|---|---|
| `demand` | every reader of the copy | holds `flock(LOCK_SH)` while it wants the copy |
| `fill` | the filler | holds `flock(LOCK_EX)` while it fills the copy |
| `native` | a writer of `F` that produces the copy itself | holds `flock(LOCK_EX)`; agents do not fill while it is held and stop filling when it appears |
| `ring` | the filler writes, readers read | shared state (§2) |
| `sock` | the filler listens | hands out the memory (§3) |
| `want/<id>` | a reader that needs a deeper ring (0.2) | holds `flock(LOCK_EX)` on a file containing its slot count (decimal, ≤ 64) |

And per flow, next to the copies:

| File | Who | Meaning |
|---|---|---|
| `D/.mxl-gpu/F/host` | GPU readers that need the host payload (0.2) | hold `flock(LOCK_SH)`; a writer that writes host grains on demand writes them while it is held (besides core MXL's `lastReadTime`) |

Probing a lock (e.g. "are there readers?") is `flock(LOCK_EX|LOCK_NB)` on an
`O_RDONLY` fd, dropped at once.

## 2. `ring`

A file of `sizeof(RingHdr)` bytes, mapped shared, little-endian, natural alignment:

| Offset | Field | Type | |
|---|---|---|---|
| 0 | magic | u32 | `0x4d584752` |
| 4 | version | u32 | 1 |
| 8 | generation | atomic u64 | +1 by every filler when it takes over |
| 16 | seq | atomic u32 | futex word: +1 on every publish and state change; waiters `FUTEX_WAIT` (shared, not private) |
| 20 | state | atomic u32 | 1 while a filler runs |
| 24 | heartbeat | atomic u64 | the filler's `CLOCK_TAI` ns, on every publish and at least every 50 ms |
| 32 | headIndex | atomic u64 | newest grain published, `UINT64_MAX` none |
| 40 | slotCount | u32 | ≤ 64 |
| 44 | fillerPid | u32 | informative |
| 48 | slotStride | u64 | bytes, multiple of 4096 |
| 56 | grainSize | u64 | bytes |
| 64 | allocSize | u64 | bytes |
| 72 | slots[64] | 32 bytes each | `index` (atomic u64, `UINT64_MAX` while written), `readyTime` (atomic u64, TAI ns), 16 bytes padding |

A reader treats the copy as gone when `state != 1` or the heartbeat is older
than its limit (default 100 ms); a heartbeat newer than its own clock is fresh.

## 3. The hand-over

The filler listens on `sock` (`SOCK_STREAM`). For each connection it sends one
message: the 64-byte `Hello` below, with one fd in `SCM_RIGHTS`, and closes.

| Offset | Field | Type |
|---|---|---|
| 0 | magic | u32 `0x4d584752` |
| 4 | version | u32 1 |
| 8 | generation | u64 |
| 16 | slotStride | u64 |
| 24 | grainSize | u64 |
| 32 | allocSize | u64 |
| 40 | slotCount | u32 |
| 44 | handleType | u32 (1 = CUDA VMM allocation, POSIX fd) |
| 48 | uuid | 16 bytes |

Readers connect from a thread that is not their media thread (a frozen filler
accepts connections in the kernel but never answers).

## 4. Filling

Taking over (holding `fill`):

1. map `ring` (create it if needed); if magic/version differ, zero it and set them;
2. `state = 0`; `generation += 1`; every slot's `index = UINT64_MAX`; `headIndex = UINT64_MAX`;
3. set `slotCount`, `slotStride`, `grainSize`, `allocSize`, `fillerPid`;
4. `unlink(sock)`, bind and listen (the old socket is stale: we hold `fill`);
5. `heartbeat = now`, `state = 1`, `seq += 1`, wake all.

Per grain `i`: `slots[i % n].index = UINT64_MAX`, write the slot on the GPU,
wait until the GPU finished, then `readyTime = now`, `index = i` (release),
`headIndex = max(headIndex, i)`, `heartbeat = now`, `seq += 1`, wake all.

Stopping: `state = 0`, `seq += 1`, wake all, close and unlink `sock`, drop `fill`.
The allocation lives on in readers that imported it.

A native writer takes `native` first, then waits for `fill` (an agent lets go
within its poll interval).

**In step (0.3).** A native writer that also writes the flow's host grains
publishes grain `i` in its copy no later than it commits the host grain `i`
(for a writer whose frames are in RAM, e.g. a capture card: upload, then commit
the host grain). A reader can therefore wait for a native copy exactly as it
would wait for the host grain. A copy filled by an agent is a cache: it is
published only after the host grain plus the upload, and later still when many
copies are filled at once.

## 5. Reading

1. Take `demand` (shared). Keep it on the file that is there: if `demand` was
   removed and created again, lock the new one.
2. Get the memory (§3) and import it (CUDA: `cuMemImportFromShareableHandle`,
   map `allocSize`; Vulkan: `VkImportMemoryFdInfoKHR`, `OPAQUE_FD`, `allocationSize = allocSize`).
3. For grain `i`, with the generation of the imported memory `g`:
   - `state != 1` or stale heartbeat: not ready (read the host grain);
   - `generation != g`: import again;
   - `slots[i % n].index == i`: use offset `(i % n) * slotStride`;
   - `> i` and not `UINT64_MAX`: too late; else wait on `seq` (futex) and look again.
4. After the GPU work that read the slot has completed: valid only if
   `slots[i % n].index == i` and `generation == g` still.
5. Whether to wait (0.3): a reader probes `native` (held: the writer's own copy,
   in step with its host grains). It may wait for a native copy as for the host
   grain. A reader with no slack (it reads the grain just committed, e.g. a
   mixer at a read offset of one grain) does not wait for an agent's copy: it
   uses it when it is there and reads the host grain otherwise. Readers with
   slack (a larger offset, a recorder) may wait for either.

## 6. Ring depth and host demand (0.2)

**Ring depth.** A reader that must ride out stalls (a recorder) asks for `N`
slots: it creates `want/<id>.tmp`, takes `LOCK_EX`, writes `N`, renames it to
`want/<id>` (so a filler never sees an unlocked request of a live reader), and
keeps the lock while it reads; it removes the file when it is done. A filler
reads every `want/<id>` whose lock is held (a file whose lock is free belongs to
a reader that is gone: remove it) and uses at least the largest `N`. A filler
whose ring is smaller allocates a bigger one and takes over again with it (§4: a
new generation; readers import again). Fillers check at least every second.

**Host demand.** A writer may write its host grains only on demand and commit
the others with `MXL_GRAIN_FLAG_INVALID` (they still carry index and timing). It
writes them while core MXL readers read the flow (`lastReadTime` within a
window) or while any process holds `D/.mxl-gpu/F/host` shared — a GPU reader
takes it when it falls back to host grains and drops it once its copy serves
it again. A writer probes it with `LOCK_EX|LOCK_NB` on its own fd.

## 7. Cleaning up

An agent may remove `g-*/` (its five files) once the flow `D/F.mxl-flow` has been
gone for a while (default 60 s) and none of `demand`, `fill`, `native` is held;
then `D/.mxl-gpu/F/` if empty. Readers recreate what they need (§5.1).

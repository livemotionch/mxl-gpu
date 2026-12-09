/*
 * mxl-gpu: GPU copies of MXL flows, as an add-on next to core MXL.
 * SPDX-License-Identifier: MIT
 *
 * A GPU copy holds the grains of one MXL flow in GPU memory, in a ring of
 * slots (slot = index % slotCount, the same byte layout as the host grain
 * payload). It lives next to the flow, never inside core MXL's files:
 *
 *   ${domain}/.mxl-gpu/${flowId}/g-${uuid8}/   (uuid8: first 4 bytes of the GPU UUID, hex)
 *     demand   readers of this copy hold a shared flock
 *     fill     the process filling the copy holds an exclusive flock
 *     native   a writer that produces the copy itself holds an exclusive flock (agents keep out)
 *     ring     shared state: generation, the grain index of every slot, a futex, a heartbeat
 *     sock     the filler hands out the memory as a file descriptor (SCM_RIGHTS)
 *     want/    a reader that needs a deeper ring holds a file here with its slot count (0.2)
 *   ${domain}/.mxl-gpu/${flowId}/host   readers that need the host payload hold a shared flock (0.2)
 *
 * The memory is a CUDA VMM allocation exported as a POSIX file descriptor
 * (MXL_GPU_HANDLE_CUDA_VMM_POSIX_FD). CUDA imports it with
 * cuMemImportFromShareableHandle, Vulkan with VK_KHR_external_memory_fd
 * (VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT); the GPU is identified by its
 * UUID (CUDA's UUID equals Vulkan's deviceUUID on NVIDIA).
 *
 * Contract: a filler marks a slot as being written (mxlGpuWriterBeginGrain),
 * writes it on the GPU, waits for the GPU, then publishes it
 * (mxlGpuWriterCommitGrain). A reader waits for grain i (mxlGpuReaderWaitGrain),
 * uses the slot on the GPU, waits for its GPU work, then checks that the slot
 * still holds grain i (mxlGpuReaderCheckGrain); only then is what it read valid.
 * Core MXL readers and writers are unchanged and see an ordinary host flow.
 */
#ifndef MXL_GPU_GPU_H
#define MXL_GPU_GPU_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

#if defined(__GNUC__) || defined(__clang__)
#   define MXL_GPU_EXPORT __attribute__((visibility("default")))
#else
#   define MXL_GPU_EXPORT
#endif

#define MXL_GPU_VERSION_MAJOR 0
#define MXL_GPU_VERSION_MINOR 2
#define MXL_GPU_VERSION_PATCH 0

/** The only handle type so far: a CUDA VMM allocation exported as a POSIX fd. */
#define MXL_GPU_HANDLE_CUDA_VMM_POSIX_FD 1u

    typedef enum mxlGpuStatus
    {
        MXL_GPU_OK = 0,
        MXL_GPU_ERR_NOT_READY = 1,   /**< no filler, no memory yet, or the filler's heartbeat is stale */
        MXL_GPU_ERR_TOO_LATE = 2,    /**< the slot holds a newer grain (or was reused while it was read) */
        MXL_GPU_ERR_TIMEOUT = 3,     /**< the grain was not there before the timeout */
        MXL_GPU_ERR_STALE = 4,       /**< the memory changed (new filler): import it again */
        MXL_GPU_ERR_INVALID_ARG = 5,
        MXL_GPU_ERR_SYSTEM = 6,      /**< a system call failed (see errno / logs) */
        MXL_GPU_ERR_LOCKED = 7,      /**< another process fills this copy */
        MXL_GPU_ERR_NO_CUDA = 8,     /**< libcuda.so.1 missing or the CUDA call failed */
        MXL_GPU_ERR_OTHER_GPU = 9,   /**< the memory is on another GPU */
    } mxlGpuStatus;

    MXL_GPU_EXPORT char const* mxlGpuStatusName(mxlGpuStatus status);

    /** The memory of a GPU copy, as handed to a reader. */
    typedef struct mxlGpuMemory_t
    {
        uint32_t version;    /**< 1 */
        uint32_t handleType; /**< MXL_GPU_HANDLE_CUDA_VMM_POSIX_FD */
        int32_t fd;          /**< a new fd owned by the caller: import it (which consumes it) or close it */
        uint32_t slotCount;
        uint64_t slotStride; /**< bytes from one slot to the next (a multiple of 4096) */
        uint64_t grainSize;  /**< bytes of a grain, as the host payload */
        uint64_t allocSize;  /**< size of the allocation, to import */
        uint64_t generation; /**< changes whenever another filler takes over: pass it to WaitGrain/CheckGrain */
        uint8_t deviceUuid[16];
        uint8_t reserved[64];
    } mxlGpuMemory;

    // ---- readers -----------------------------------------------------------

    typedef struct mxlGpuReader_t* mxlGpuReader;

    /**
     * Ask for the GPU copy of flow `flowId` in `domain` on the GPU `deviceUuid`.
     * Takes the demand lock (so an agent fills the copy if the flow's writer does
     * not) and connects to the filler in the background: never blocks on it.
     * `options`: JSON or NULL; {"staleMs": 100} = how old a heartbeat may be,
     * {"slots": N} = the ring this reader needs (e.g. a recorder that must ride
     * out a stall: 15 slots = 300 ms at 50 Hz). Fillers size the ring to the
     * largest request (at most 64); growing a running copy starts a new generation.
     */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCreateReader(char const* domain, char const* flowId, uint8_t const deviceUuid[16], char const* options,
        mxlGpuReader* reader);

    /**
     * The current memory, with a new fd for the caller. MXL_GPU_ERR_NOT_READY
     * while there is none (connect still running, no filler). Call it at the start
     * and whenever WaitGrain/CheckGrain return MXL_GPU_ERR_STALE.
     */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuReaderGetMemory(mxlGpuReader reader, mxlGpuMemory* memory);

    /**
     * Wait up to `timeoutNs` until the slot of grain `index` holds it. On
     * MXL_GPU_OK, *offset is the slot's byte offset in the allocation and
     * *readyTime the TAI time it was published (may be NULL).
     */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuReaderWaitGrain(mxlGpuReader reader, uint64_t generation, uint64_t index, uint64_t timeoutNs, uint64_t* offset,
        uint64_t* readyTime);

    /** After using the slot (GPU work complete): MXL_GPU_OK if it still holds grain `index`. */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuReaderCheckGrain(mxlGpuReader reader, uint64_t generation, uint64_t index);

    /** The newest grain index published, or UINT64_MAX. */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuReaderGetHead(mxlGpuReader reader, uint64_t* head);

    /**
     * Whether this reader needs the flow's host payload too (0.2): while any
     * reader wants it, a writer that writes its host grains on demand writes
     * them (mxlGpuHostWanted). Take it when falling back to host grains, drop it
     * once the GPU copy serves again. Never blocks for long.
     */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuReaderWantHost(mxlGpuReader reader, bool want);

    /**
     * Whether the copy is filled by the flow's own writer (0.3; protocol §4, `native`).
     * A native copy is the writer's output: it is ready no later than the host grain
     * (a writer that also writes host grains commits the GPU grain first), so a
     * reader may wait for it as it would for the host grain. A copy filled by an
     * agent is a cache: it is ready only some time after the host grain, so a
     * reader with no slack (it reads the grain just committed) should not wait for
     * it: use it when it is there, else read the host grain. Probed in the
     * background every ~100 ms; cheap to call per grain.
     */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuReaderIsNative(mxlGpuReader reader, bool* native);

    /** Drops the demand. Imports the caller made stay valid until the caller frees them. */
    MXL_GPU_EXPORT void mxlGpuReleaseReader(mxlGpuReader reader);

    // ---- writers (fillers) ------------------------------------------------------

    typedef struct mxlGpuWriter_t* mxlGpuWriter;

    /** The flow's own writer: agents keep out of this copy (and stop filling it). */
#define MXL_GPU_WRITER_NATIVE 0x1u

    typedef struct mxlGpuWriterConfig_t
    {
        uint32_t version;    /**< 1 */
        uint32_t flags;      /**< MXL_GPU_WRITER_NATIVE */
        uint32_t handleType; /**< MXL_GPU_HANDLE_CUDA_VMM_POSIX_FD */
        int32_t fd;          /**< the exported memory; the library keeps a duplicate */
        uint32_t slotCount;  /**< at most 64 */
        uint32_t pad;
        uint64_t slotStride;
        uint64_t grainSize;
        uint64_t allocSize;
        uint8_t deviceUuid[16];
        uint8_t reserved[64];
    } mxlGpuWriterConfig;

    /**
     * Become the filler of a copy. Without MXL_GPU_WRITER_NATIVE it fails with
     * MXL_GPU_ERR_LOCKED when another process fills it; with it, it first takes
     * the native lock and then waits up to `lockTimeoutNs` for an agent to let go.
     */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCreateWriter(char const* domain, char const* flowId, mxlGpuWriterConfig const* config, uint64_t lockTimeoutNs,
        mxlGpuWriter* writer);

    /** Marks the slot of `index` as being written; *offset = its byte offset. */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuWriterBeginGrain(mxlGpuWriter writer, uint64_t index, uint64_t* offset);

    /** Publishes grain `index`. Only after the GPU work writing it has completed. */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuWriterCommitGrain(mxlGpuWriter writer, uint64_t index);

    /** Tells readers the filler is alive (CommitGrain does too). */
    MXL_GPU_EXPORT void mxlGpuWriterHeartbeat(mxlGpuWriter writer);

    /** Whether any reader holds this copy's demand lock. */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuWriterHasReaders(mxlGpuWriter writer, bool* readers);

    MXL_GPU_EXPORT uint64_t mxlGpuWriterGeneration(mxlGpuWriter writer);

    /**
     * The largest ring readers of this copy asked for ({"slots": N}), 0 when none
     * did (0.2). A filler whose ring is smaller allocates a bigger one and
     * becomes the filler again with it (release, then create): readers import
     * the new memory (one generation later).
     */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuWriterWantedSlots(mxlGpuWriter writer, uint32_t* slots);

    /** The same without being the filler (an agent deciding how big a ring to allocate). */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuWantedSlots(char const* domain, char const* flowId, uint8_t const deviceUuid[16], uint32_t* slots);

    /** Stops filling: readers see MXL_GPU_ERR_NOT_READY / STALE and fall back. */
    MXL_GPU_EXPORT void mxlGpuReleaseWriter(mxlGpuWriter writer);

    // ---- host demand (for writers that produce on the GPU) ------------------------------

    /**
     * Whether a core MXL reader read the flow's host grains within `windowNs`
     * (core MXL's lastReadTime, updated through the flow's access file). A
     * writer that draws on the GPU writes the host payload only then, and marks
     * the host grain MXL_GRAIN_FLAG_INVALID otherwise. `mxlInstance` and the
     * flow must be the writer's own.
     */
    typedef struct mxlGpuHostDemand_t* mxlGpuHostDemand;
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCreateHostDemand(void* mxlInstance, char const* flowId, mxlGpuHostDemand* demand);
    /**
     * As mxlGpuCreateHostDemand, and also counts GPU readers that want the host
     * payload (mxlGpuReaderWantHost) on any GPU (0.2). `domain`: the flow's domain.
     */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCreateHostDemandEx(void* mxlInstance, char const* domain, char const* flowId, mxlGpuHostDemand* demand);
    MXL_GPU_EXPORT bool mxlGpuHostWanted(mxlGpuHostDemand demand, uint64_t windowNs);
    MXL_GPU_EXPORT void mxlGpuReleaseHostDemand(mxlGpuHostDemand demand);

    // ---- CUDA helpers (libcuda.so.1 loaded at run time) ------------------------------

    /** The CUDA ordinal of the GPU with this UUID (as seen in this container). */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCudaOrdinal(uint8_t const deviceUuid[16], int* ordinal);
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCudaUuid(int ordinal, uint8_t deviceUuid[16]);

    typedef struct mxlGpuCudaMemory_t* mxlGpuCudaMemory;

    /**
     * Allocates `slotCount` slots of `grainSize` bytes on GPU `ordinal` (CUDA VMM,
     * exportable), maps it read-write in the device's primary context and fills
     * `config` (fd, sizes, UUID) for mxlGpuCreateWriter. *devicePtr = its address.
     */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCudaAllocate(int ordinal, uint64_t grainSize, uint32_t slotCount, mxlGpuWriterConfig* config,
        uint64_t* devicePtr, mxlGpuCudaMemory* memory);

    /** Imports a reader's memory (consumes memory->fd) into GPU `ordinal`'s primary context. */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCudaImport(int ordinal, mxlGpuMemory* memory, uint64_t* devicePtr, mxlGpuCudaMemory* imported);

    /**
     * Writer-side upload (0.3): a writer that has its frames in RAM (a capture card,
     * a software source) uploads each grain into its own native copy before it
     * commits the host grain, so both are ready at the same time and no agent is
     * in the path. An uploader owns a CUDA stream on GPU `ordinal`; host ranges it
     * sees are registered (page-locked, read-only where the GPU supports it) once
     * per address, so the upload is a DMA from the mapping itself (e.g. the flow's
     * grain in the MXL tmpfs). A range that can't be registered is still copied
     * (pageable, slower). The primary context blocks on the GPU instead of
     * spinning when the uploader creates it.
     */
    typedef struct mxlGpuCudaUploader_t* mxlGpuCudaUploader;
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCudaCreateUploader(int ordinal, mxlGpuCudaUploader* uploader);
    /**
     * Registers a host range once (e.g. a whole grain, before uploading it in
     * slices). Optional: an upload registers its own range when none of its pages
     * is registered yet; a range that shares a page with a registered one is copied
     * pageable (slower). Register whole grains when uploading in parts.
     */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCudaRegisterHost(mxlGpuCudaUploader uploader, void const* src, uint64_t size);
    /** Copies `size` bytes from `src` (RAM) to `devicePtr` and waits until they are on the GPU. */
    MXL_GPU_EXPORT mxlGpuStatus mxlGpuCudaUpload(mxlGpuCudaUploader uploader, uint64_t devicePtr, void const* src, uint64_t size);
    /** Unregisters every range and destroys the stream. */
    MXL_GPU_EXPORT void mxlGpuCudaReleaseUploader(mxlGpuCudaUploader uploader);

    /** Unmaps and releases (an allocation or an import). */
    MXL_GPU_EXPORT void mxlGpuCudaFree(mxlGpuCudaMemory memory);

#ifdef __cplusplus
}
#endif

#endif

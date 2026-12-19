/* Versioned shared runtime ABI. Link one scoped_runtime object per executable.
 * All coordinates are zero-based physical offsets with exclusive upper bounds.
 * Host allocations are borrowed and must remain stable until unregister,
 * retirement or context close.
 * One caller at a time may execute work in a context. Different contexts may
 * execute concurrently if their host accesses do not conflict. */
#ifndef FORT_SCOPED_RUNTIME_H
#define FORT_SCOPED_RUNTIME_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define FORT_SCOPE_ABI_VERSION 1
typedef uint64_t fort_scope_t;
typedef uint64_t fort_buffer_t;
typedef uint64_t fort_scope_domain_t;
/* Optional submission provenance. Full SHA256 identities resolve through the
 * compiler manifest. Unbound fields are explicitly unknown. Diagnostic calls
 * never change numerical status, coherence or scheduling; tracing disabled
 * returns before a context lookup. Masked fields are updated; null/empty IDs
 * clear them. Unmasked fields are preserved. Mask zero only saves state.
 * Strings must be NUL-terminated within 65 bytes; invalid IDs become unknown.
 * Saved state is caller-owned and restores the attribution of the caller. */
#define FORT_SCOPE_TRACE_ABI_VERSION 1
enum fort_scope_trace_field {
    FORT_SCOPE_TRACE_PROCEDURE = 1, FORT_SCOPE_TRACE_IMPLEMENTATION = 2, FORT_SCOPE_TRACE_ALL = 3
};
typedef struct fort_scope_trace_state_v1 {
    uint32_t version, reserved;
    char procedure[65], implementation[65];
} fort_scope_trace_state_v1;
void fort_scope_trace_set_v1(fort_scope_t context, uint32_t update_mask, const char *procedure,
                            const char *implementation, fort_scope_trace_state_v1 *previous);
void fort_scope_trace_restore_v1(fort_scope_t context, const fort_scope_trace_state_v1 *previous);
enum fort_scope_status {
    FORT_SCOPE_OK = 0, FORT_SCOPE_ARGUMENT = 1, FORT_SCOPE_STALE = 2,
    FORT_SCOPE_ALIAS = 3, FORT_SCOPE_RESOURCE = 4, FORT_SCOPE_BOUNDARY = 5,
    FORT_SCOPE_EXECUTION = 6, FORT_SCOPE_UNINITIALIZED = 7, FORT_SCOPE_STATE = 8,
    // Not an error: an entry was compiled for values of its scalars under which its iterations are
    // independent, the values it was called with are others, and nothing was done.
    FORT_SCOPE_DECLINED = 9
};
enum fort_scope_type {
    FORT_SCOPE_BYTES = 0, FORT_SCOPE_REAL32 = 1, FORT_SCOPE_REAL64 = 2,
    FORT_SCOPE_INTEGER32 = 3, FORT_SCOPE_LOGICAL = 4
};
enum fort_scope_access_flags {
    FORT_SCOPE_READ_ALL = 1, FORT_SCOPE_WRITE_ALL = 2, FORT_SCOPE_OVERWRITE_ALL = 4
};
#define FORT_SCOPE_COMPLETION_ABI_VERSION 1
typedef struct fort_scope_completion_stats_v1 {
    uint32_t version, reserved;
    uint64_t event_records, event_queries, event_waits, stream_waits;
    uint64_t created_events, reused_events, independent_host_tasks;
} fort_scope_completion_stats_v1;
typedef struct fort_scope_section {
    const size_t *lower;
    const size_t *upper;
} fort_scope_section;
typedef struct fort_scope_access {
    uint32_t flags;
    size_t read_count;
    const fort_scope_section *reads;
    size_t write_count;
    const fort_scope_section *writes;
    size_t overwrite_count;
    const fort_scope_section *overwrites;
} fort_scope_access;
typedef struct fort_scope_layout {
    uint32_t rank, type;
    size_t element_bytes;
    void *host;
    const size_t *extents;
    const int64_t *lower_bounds;
    uint64_t generation;
} fort_scope_layout;
typedef struct fort_scope_stats {
    uint64_t uploads, downloads, upload_bytes, download_bytes;
    uint64_t allocations, allocated_bytes, peak_device_bytes;
    uint64_t launches, waits, reconciliations;
} fort_scope_stats;

/* One buffer of a numerical task with the sections the task reads and writes. */
typedef struct fort_scope_plan_binding {
    fort_buffer_t buffer;
    fort_scope_access access;
} fort_scope_plan_binding;
uint32_t fort_scope_abi_version(void);
const char *fort_scope_error(void);
int fort_scope_create(int device, fort_scope_t *context);
/* A context owns the device copies of the buffers registered in it, their
 * coherence and completion dependencies, and the queue of the work that runs
 * in it, from create to close. Close publishes every buffer to the host and
 * requires no prepared access or workspace lease. The functions named domain
 * take the same handle as a fort_scope_domain_t. */
/* Metadata only: query the ordinal before creating a provider's device
 * workspace. Does not select/initialize CUDA; allowed on a failed context. */
int fort_scope_domain_device_get_v1(fort_scope_domain_t domain, int *device);
/* Account externally allocated persistent/peak workspace, WITHOUT allocating
 * another buffer. Reserve a conservative cap before provider construction,
 * shrink after its measured/queryable footprint is known, release only after
 * provider destruction/completion. Lease tokens are context-specific. Claims
 * count against the budget of the payload. Release is allowed on a failed
 * context. Resize/growth is transactional; reservation never evicts a prepared buffer.
 * These calls may not be invoked from an external worker callback. */
int fort_scope_domain_workspace_reserve_v1(fort_scope_domain_t domain, size_t bytes, uint64_t *lease);
int fort_scope_domain_workspace_resize_v1(fort_scope_domain_t domain, uint64_t lease, size_t bytes);
int fort_scope_domain_workspace_release_v1(fort_scope_domain_t domain, uint64_t lease);
/* Configure before CUDA initialization. Budget counts full-layout payloads,
 * independently of the sections transferred. */
int fort_scope_set_device_budget(fort_scope_t context, size_t bytes);
/* The budget for a context whose caller states none: FORT_RESIDENT_DEVICE_BUDGET
 * (bytes, or a count with K, M or G) when set, otherwise the memory free on the
 * device now less a reserve of one sixteenth of the device, at least 512 MiB,
 * for what the driver and libraries allocate outside the budget. Selects the
 * device to ask it and restores the caller's selection. Returns ARGUMENT when
 * the variable has any other value. */
int fort_scope_device_budget_default_v1(int device, size_t *bytes);
/* The context's budget and the part of it that no field copy or external
 * workspace claims at this moment. Fields that are not on the device
 * yet claim nothing, so this is a cap for a workspace, not a forecast. */
int fort_scope_domain_budget_get_v1(fort_scope_domain_t domain, size_t *budget, size_t *unclaimed);
int fort_scope_completion_stats_get_v1(fort_scope_t context, fort_scope_completion_stats_v1 *stats);
int fort_scope_register(fort_scope_t context, uint64_t identity, uint64_t generation,
                        const fort_scope_layout *layout, int host_initialized, fort_buffer_t *buffer);
/* A source definition event, such as entry to a plain numeric INTENT(OUT)
 * dummy. Forget semantic definitions while retaining physical mirror versions
 * for native continuation/publication. No transfer or completion wait occurs.
 * Explicit discard_v1 additionally discards the physical values. No access
 * may be prepared on the affected buffer. */
int fort_scope_forget_definition(fort_scope_t context, fort_buffer_t buffer);
int fort_scope_layout_get(fort_scope_t context, fort_buffer_t buffer, fort_scope_layout *layout);
/* Acquire all canonical resources of one numerical task transactionally.
 * Every handle, effect, required definition and resulting coherence state is
 * checked before any allocation or transfer. Duplicate handles are rejected;
 * callers combine read-only aliases before acquisition. On success all
 * accesses are prepared. A host task waits only for required downloads and
 * overlapping uploads that borrow its written host sections. Current host
 * read mirrors and disjoint host writes execute without waiting on unrelated
 * GPU work. Completion events are shared across each transfer batch.
 * On failure no access is prepared and no numerical write is committed;
 * successful allocation/transfer caches may remain.
 * A failed batch leaves no download in flight: it waits for those it queued,
 * and where that wait fails it returns FORT_SCOPE_EXECUTION and fails the
 * context.
 * Device pointer outputs are written only on success and are required for
 * nonempty device batches. Work on them follows the stream rule of
 * device_begin, up to the end call of each resource.
 * An empty batch does not initialize CUDA or wait for unrelated device work.
 * Existing end/cancel calls complete each acquired resource. */
int fort_scope_access_begin_v1(fort_scope_t context, const fort_scope_plan_binding *bindings,
                               size_t count, int device, void **devices);
/* Acquire conservative may-access envelopes of unchanged original CPU work.
 * Caller must prove complete effects, stable canonical storage and synchronous
 * completion. All tracked physical values in read/preservation regions reach
 * the host; unknown holes are neither copied nor declared initialized. Pending
 * conflicting device work and overlapping DMA readers obey ordinary task
 * ordering. READ retains device replicas. Successful host_end invalidates
 * possible writes on the device, but only proved overwrites add definitions.
 * The source body executes exactly once after successful acquisition. Complete
 * every binding with host_end; cancel only before that body starts. Failures
 * after source execution must never cause replay. Numerical/device access uses
 * access_begin_v1 and retains its strict initialization requirements. */
int fort_scope_original_host_begin_v1(fort_scope_t context, const fort_scope_plan_binding *bindings,
                                       size_t count);
/* Checked opaque device transaction. Bindings describe physical canonical
 * roots, using the same exact read/write/overwrite rules as generated tasks.
 * Types/ranks/element sizes are checked before any access or provider call.
 * Views and their descriptor arrays are borrowed ONLY until callback return.
 * Device pointers address physical allocation origins (not interior sections).
 * All provider work must use the supplied context stream and retain no view.
 * No runtime API may be called inside the callback (context mutex held).
 * started is initialized to -1: the worker MUST write 0 on a checked rejection
 * before enqueue, and write 1 BEFORE its first enqueue attempt. Success with
 * nonempty bindings requires started=1; unreported state, exceptions, and any
 * failure after an enqueue attempt poison the context. Native replay
 * is then forbidden. Explicit prework rejection cancels every prepared write;
 * cached allocations/read mirrors may remain. Success commits exact effects
 * and may be asynchronous; normal host access/wait/close observes its
 * completion. A zero binding count invokes no callback and initializes no CUDA.
 * This is not a definition proof or a claim that one opaque operation is
 * exactly one CUDA kernel. */
#define FORT_SCOPE_EXTERNAL_ABI_VERSION 1
typedef struct fort_scope_external_binding_v1 {
    fort_buffer_t buffer;
    uint32_t type, rank;
    size_t element_bytes;
    fort_scope_access access;
} fort_scope_external_binding_v1;
typedef struct fort_scope_external_view_v1 {
    fort_buffer_t buffer;
    uint64_t generation;
    uint32_t type, rank;
    size_t element_bytes, bytes;
    const size_t *extents, *strides; /* strides are in BYTES */
    const int64_t *lower_bounds;
    void *device;
} fort_scope_external_view_v1;
typedef struct fort_scope_external_call_v1 {
    uint32_t version, reserved;
    const fort_scope_external_binding_v1 *bindings;
    size_t binding_count;
    uint64_t workspace_lease;
    size_t workspace_bytes;
} fort_scope_external_call_v1;
typedef struct fort_scope_external_report_v1 {
    uint32_t version;
    int32_t status;
    uint32_t started, committed;
} fort_scope_external_report_v1;
typedef int (*fort_scope_external_worker_v1)(void *user, const fort_scope_external_view_v1 *views,
                                             size_t count, void *stream, int *started);
int fort_scope_external_execute_v1(fort_scope_t context, const fort_scope_external_call_v1 *call,
                                   fort_scope_external_worker_v1 worker, void *user,
                                   fort_scope_external_report_v1 *report);
/* Explicit observation publishes every tracked physical section of the selected
 * canonical resources with one host wait. Unknown definitions remain unknown,
 * including current representations surviving a semantic definition kill.
 * Discard forgets values without publication and retains reusable storage.
 * Retire destroys a dead resource without publication and completes borrowed
 * host-memory uses before returning; its handle becomes stale. */
int fort_scope_observe_v1(fort_scope_t context, const fort_buffer_t *buffers, size_t count);
int fort_scope_discard_v1(fort_scope_t context, fort_buffer_t buffer);
/* Dead values of a buffer its owner is about to define again. The values stay
 * where a queued task touches the buffer, so that the queue is not submitted,
 * and where all of them are on the device and none on the host, so that
 * defining them again changes no state: the new definition replaces them.
 * Otherwise like discard. */
int fort_scope_recycle_v1(fort_scope_t context, fort_buffer_t buffer);
int fort_scope_retire_v1(fort_scope_t context, fort_buffer_t buffer);
/* The latest write version of the buffers.
 * One clock of the context advances at every write it accepts, and the buffer
 * written takes its value: at registration, at the begin of a host, device or
 * external access that may write it, where queued work that may write it is
 * accepted (before it runs), and where its values are forgotten or discarded.
 * So the answer is the same twice only where no write to these buffers was
 * accepted between.
 * Reads, observation, eviction and completion move nothing. */
int fort_scope_write_version_v1(fort_scope_t context, const fort_buffer_t *buffers, size_t count,
                                uint64_t *version);
int fort_scope_host_begin(fort_scope_t context, fort_buffer_t buffer, const fort_scope_access *access);
int fort_scope_host_end(fort_scope_t context, fort_buffer_t buffer);
/* Work that reads or writes the device pointer between device_begin and
 * device_end goes on the context stream, between gpu_enter, which returns it,
 * and gpu_leave: the runtime queues its transfers and kernels there, before
 * and after the access, and orders them with no other stream. Work on any
 * other stream, the legacy default stream included, must start after the
 * context stream has run all that was queued on it when device_begin
 * returned, and finish before device_end. */
int fort_scope_device_begin(fort_scope_t context, fort_buffer_t buffer, const fort_scope_access *access, void **device);
int fort_scope_device_end(fort_scope_t context, fort_buffer_t buffer);
/* Reserve an entire task footprint before constructing its kernel arguments.
 * Duplicate handles return the same pointer. An impossible unique footprint
 * fails before eviction, transfer or output mutation. Under memory pressure,
 * accepted queued work is submitted before unrequested LRU allocations are
 * evicted. Exact dirty values are published; semantic definitions and host
 * mirrors survive. Prepared accesses cannot be evicted. */
int fort_scope_device_reserve_many_v1(fort_scope_t context, const fort_buffer_t *buffers,
                                      size_t count, void **devices);
#define FORT_SCOPE_RESIDENCY_ABI_VERSION 1
typedef struct fort_scope_residency_stats_v1 {
    uint32_t version, reserved;
    uint64_t reserve_batches, requested_resources, reuse_hits;
    uint64_t evictions, evicted_bytes, dirty_evictions, dirty_download_bytes, pressure_flushes;
} fort_scope_residency_stats_v1;
int fort_scope_residency_stats_get_v1(fort_scope_t context, fort_scope_residency_stats_v1 *stats);
/* Cancel only before the associated numerical operation has started. */
int fort_scope_cancel_access(fort_scope_t context, fort_buffer_t buffer);
/* gpu_enter selects the context device; gpu_leave restores the caller's device.
 * The returned stream is used by ALL generated launches in this context. */
int fort_scope_gpu_enter(fort_scope_t context, int *previous_device, void **stream);
int fort_scope_gpu_leave(fort_scope_t context, int previous_device);
int fort_scope_note_launch(fort_scope_t context);
/* Queued kernels are submitted as one CUDA graph on the context stream, each
 * node depending on its predecessor, which preserves kernel boundaries. The
 * keys of the queued tasks select an executable graph to replay. A change of
 * topology (kernel functions or argument counts) rebuilds it; a replay updates
 * the kernel parameters, dimensions and shared memory that changed. A kernel
 * argument containing a device pointer must refer to reserved context storage.
 * A failed launch poisons the context and must never be replayed as native
 * work. The CPU reference backend returns RESOURCE when it would submit. */
#define FORT_SCOPE_GRAPH_ABI_VERSION 1
typedef struct fort_scope_kernel_v1 {
    uint32_t version, reserved;
    const void *function;
    uint32_t grid[3], block[3];
    size_t shared_bytes;
    void *const *arguments;
    size_t argument_count;
} fort_scope_kernel_v1;
typedef struct fort_scope_graph_stats_v1 {
    uint32_t version, reserved;
    uint64_t creations, instantiations, rebuilds, submissions, replays;
    uint64_t parameter_updates, logical_kernels, live_graphs, destructions;
} fort_scope_graph_stats_v1;
typedef struct fort_scope_graph_task_v1 {
    fort_scope_kernel_v1 kernel;
    const fort_scope_plan_binding *bindings;
    size_t binding_count;
} fort_scope_graph_task_v1;
typedef struct fort_scope_graph_queue_stats_v1 {
    uint32_t version, queue_enabled, graphs_enabled, reserved;
    uint64_t accepted_tasks, submissions, conflict_flushes, explicit_flushes;
    uint64_t pending_tasks, peak_pending_tasks, copied_argument_bytes;
    uint64_t direct_submissions, direct_kernels, graph_resource_fallbacks;
} fort_scope_graph_queue_stats_v1;
/* Defer one checked task across generated worker boundaries. The runtime owns
 * copies of all argument values and effect coordinates after success. Sizes
 * match the compiled kernel parameter types. Host accesses drain conflicting
 * queued tasks and dependency ancestors; independent work remains queued.
 * Explicit flush permits callers to trade submission batching for overlap.
 * Cancel discards only work that has never been submitted and is explicit.
 * The queue also submits itself once the launches it holds start 2^18 device
 * threads or more, so that the device does not wait for work of that size;
 * FORT_SCOPE_GRAPH_QUEUE_WORK sets another count, and 0 none.
 * A context keeps the 1,024 sequences of launches it submitted last, with
 * their graphs, and builds again one that comes back after that;
 * FORT_SCOPE_GRAPH_CACHE sets another positive count.
 * Context policies are captured at create: FORT_SCOPE_GRAPH_QUEUE=0 submits
 * each accepted task immediately; FORT_SCOPE_CUDA_GRAPHS=0 uses ordered direct
 * launches. Create returns ARGUMENT when one of these four variables or
 * FORT_RUNTIME_TRACE has a value that it does not take. Recoverable
 * prelaunch graph resource failures also use direct launches. Numerical
 * launch/execution failure poisons the context. */
int fort_scope_graph_enqueue_v1(fort_scope_t context, uint64_t code_key,
                                const fort_scope_graph_task_v1 *task, const size_t *argument_sizes);
/* Defer one launch whose kernel runs several members concurrently. Each member
 * has its own effects. The launch is accepted only when no member reads or
 * writes a section that another member writes, judged on the actual sections;
 * otherwise this returns BOUNDARY and queues nothing, and the caller runs the
 * members one after another. An accepted launch carries the union of the
 * members' effects. Other statuses are those of graph_enqueue. */
typedef struct fort_scope_graph_member_v1 {
    const fort_scope_plan_binding *bindings;
    size_t binding_count;
} fort_scope_graph_member_v1;
int fort_scope_graph_enqueue_members_v1(fort_scope_t context, uint64_t code_key,
                                        const fort_scope_kernel_v1 *kernel, const size_t *argument_sizes,
                                        const fort_scope_graph_member_v1 *members, size_t member_count);
int fort_scope_graph_flush_v1(fort_scope_t context);
int fort_scope_graph_queue_cancel_v1(fort_scope_t context);
int fort_scope_graph_queue_stats_get_v1(fort_scope_t context, fort_scope_graph_queue_stats_v1 *stats);
int fort_scope_graph_stats_get_v1(fort_scope_t context, fort_scope_graph_stats_v1 *stats);
/* Numerical clients report execution errors after work has started. This
 * poisons the context; report_error alone only preserves a diagnostic. */
int fort_scope_execution_error(fort_scope_t context, const char *message);
int fort_scope_report_error(int status, const char *message);
int fort_scope_wait(fort_scope_t context);
/* Allowed on a failed context, for diagnostics. */
int fort_scope_stats_get(fort_scope_t context, fort_scope_stats *stats);
int fort_scope_unregister(fort_scope_t context, fort_buffer_t buffer);
int fort_scope_close(fort_scope_t context);
/* Free a context without publishing any value of its device copies.
 * It takes a context with an execution failure, which close refuses, and also
 * one without.
 * Work still queued was never submitted, and never runs.
 * Unfinished accesses and outstanding workspace leases go with the context.
 * The device's use of the host memory that the context borrows is waited for
 * where the device allows it.
 * The device copies, graphs, events, pool and stream are freed each apart from
 * the others.
 * The handle, and with it the leases, are stale afterwards, whatever the
 * result.
 * Returns FORT_SCOPE_EXECUTION where the end of that use of host memory could
 * not be seen: the memory must not be reused then. */
int fort_scope_dispose_v1(fort_scope_t context);

#ifdef __cplusplus
}
#endif
#endif

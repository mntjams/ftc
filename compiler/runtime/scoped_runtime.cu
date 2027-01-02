/* Shared state implementation: compile once with nvcc, or with
 * -DFORT_SCOPE_CPU_TEST for the isolated coherence reference backend.
 * That one declines launches, unless -DFORT_SCOPE_CPU_KERNELS says that the
 * kernels are host functions, as in the host backend of the tests. */
#include "scoped_runtime.h"
#include "scoped_faults.hpp"
#include "section_copy.hpp"
#include "scoped_regions.hpp"
#include "floating_environment.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef FORT_SCOPE_CPU_TEST
struct BackendResources {};
struct BackendEvent {};
#else
#include <cuda_runtime.h>
#include "scoped_cuda_resources.hpp"
using BackendEvent = cudaEvent_t;
struct BackendResources : fort_scoped::cuda_resources::Resources {
    std::vector<cudaEvent_t> completion_events, available_completion_events;
};
#endif

namespace {
using namespace fort_scoped::coherence;
using fort_scoped::injected;
struct Error : std::runtime_error {
    int status;
    Error(int status_, const char *message) : std::runtime_error(message), status(status_) {}
};
thread_local char last_error[512]{}; // Diagnostic only; never an implicit context.
void diagnostic(const char *message) noexcept {
    std::strncpy(last_error, message, sizeof(last_error)-1);
    last_error[sizeof(last_error)-1] = '\0';
}
void require(bool condition, int status, const char *message) {
    if (!condition) throw Error(status, message);
}
size_t multiply(size_t a, size_t b) {
    require(!b || a <= std::numeric_limits<size_t>::max() / b, FORT_SCOPE_ARGUMENT, "array byte extent overflow");
    return a * b;
}
// The number in digits at the start of the text, with `end` after its last digit.
// None where the text starts with anything else, such as a sign or a blank, or where the number is out of range.
std::optional<uint64_t> read_digits(const char *text, char *&end) {
    if (*text < '0' || *text > '9') return std::nullopt;
    errno = 0;
    const uint64_t number = std::strtoull(text,&end,10);
    if (errno) return std::nullopt;
    return number;
}
uint64_t read_count(const char *name, uint64_t fallback) {
    const char *text = std::getenv(name);
    if (!text) return fallback;
    char *end = nullptr;
    const auto count = read_digits(text,end);
    if (!count || *end) {
        const auto message = std::string(name)+" must be an integer from 0 to "+
                             std::to_string(std::numeric_limits<uint64_t>::max());
        throw Error(FORT_SCOPE_ARGUMENT,message.c_str());
    }
    return *count;
}
// The value of an environment variable that takes 0 for off and 1 for on, and `fallback` where it is not set.
bool read_switch(const char *name, bool fallback) {
    const char *text = std::getenv(name);
    if (!text) return fallback;
    if (std::strcmp(text,"0") && std::strcmp(text,"1"))
        throw Error(FORT_SCOPE_ARGUMENT,(std::string(name)+" must be 0 or 1").c_str());
    return *text == '1';
}
struct Completion {
    bool complete = false;
    BackendEvent event{};
};
struct UploadReader {
    Region sections;
    std::shared_ptr<Completion> completion;
};
struct Buffer {
    fort_buffer_t handle;
    uint64_t identity, generation;
    uint32_t type;
    size_t element_bytes, bytes;
    void *host, *device = nullptr;
    uint64_t last_device_use = 0;
    std::vector<size_t> extents, strides;
    std::vector<int64_t> lower;
    AccessState state;
    // The queue's part of the buffer: the bindings it holds for it, how many of them change its coherence
    // state, and the state once all of them have run. `after` is worked out when a binding first needs it and
    // again only after the buffer itself changed.
    size_t queued = 0, queued_changes = 0;
    AccessState after;
    bool after_fresh = false;
    // Every element is defined and current on the device: device work then changes the state only by
    // writing where the host has a current copy too.
    bool device_whole = false;
    // Its place among the resources of the submission that is being prepared.
    uint64_t submission = 0;
    size_t resource = 0;
    // The last request for device storage that named it.
    uint64_t reservation = 0;
    Region unfenced_uploads;
    std::vector<UploadReader> upload_readers;
    std::optional<Prepared> prepared;
    // The write version: the context's write clock when it last accepted a write to the buffer (see
    // fort_scope_write_version_v1).
    uint64_t written = 0;
    Box full() const { return {Coordinates(extents.size()), Coordinates(extents)}; }
};
// The coherence state of the buffer changed: what was worked out from it no longer holds.
void changed(Buffer &b) {
    const Box all = b.full();
    const auto whole = [&](const Region &region) {
        return region.size()==1 && region[0].lo==all.lo && region[0].hi==all.hi;
    };
    b.after_fresh = false;
    b.device_whole = whole(b.state.initialized) && whole(b.state.device_current);
}
// Device work with these effects leaves the coherence state of the buffer as it is.
bool keeps_state(Buffer &b, const Effects &e) {
    if (b.device_whole && (e.writes.empty() || b.state.host_current.empty())) return true;
    return device_effects_keep_state(b.state,e);
}
struct QueuedBinding {
    fort_buffer_t buffer;
    std::shared_ptr<const Effects> effects;
    // The buffer: it stays where it is while work is queued for it.
    Buffer *resource = nullptr;
    // It changed the coherence state its buffer had after the work queued before it.
    bool changes = false;
};
struct BoundEffects { fort_buffer_t buffer; Effects effects; };
// What a launch does to its buffers: the effects of its members, united by buffer. An entry comes with the same
// bindings call after call, so this is worked out once for each list of them: `key` holds the words of the
// list (see launch_plan).
struct LaunchPlan {
    std::vector<size_t> key;
    std::vector<QueuedBinding> bindings;
    // One bit per buffer handle, modulo 64: tasks with disjoint sets share no buffer.
    uint64_t buffers = 0;
};
struct QueuedTask {
    fort_scope_kernel_v1 kernel;
    // Numerical work may be submitted by a later native access. Retain its
    // original diagnostic position independently of that flush boundary.
    std::unique_ptr<fort_scope_trace_state_v1> provenance;
    // A single allocation with a suitably aligned start for every argument.
    struct alignas(std::max_align_t) Word { unsigned char bytes[alignof(std::max_align_t)]; };
    std::vector<Word> values;
    std::vector<void *> arguments;
    std::vector<QueuedBinding> bindings;
    // One bit per buffer handle, modulo 64: tasks with disjoint sets share no buffer.
    uint64_t buffers = 0;
    uint64_t capture_arguments(const size_t *sizes) {
        const auto count=kernel.argument_count;
        require(!count || (sizes && kernel.arguments),FORT_SCOPE_ARGUMENT,"missing queued kernel arguments or sizes");
        const auto words_for=[](size_t bytes) { return 1+(bytes-1)/sizeof(Word); };
        size_t words=0;
        uint64_t bytes=0;
        for (size_t i=0;i<count;++i) {
            require(kernel.arguments[i] && sizes[i],FORT_SCOPE_ARGUMENT,"invalid queued kernel argument");
            const size_t width=words_for(sizes[i]);
            require(width<=values.max_size()-words,FORT_SCOPE_ARGUMENT,"queued argument padding overflows size_t");
            words+=width;
            bytes+=sizes[i];
        }
        values.resize(words);
        arguments.reserve(count);
        size_t offset=0;
        for (size_t i=0;i<count;++i) {
            arguments.push_back(values.data()+offset);
            std::memcpy(arguments.back(),kernel.arguments[i],sizes[i]);
            offset+=words_for(sizes[i]);
        }
        kernel.arguments=arguments.data();
        return bytes;
    }
};
inline uint64_t add_work(uint64_t held, uint64_t work) noexcept {
    constexpr auto limit=std::numeric_limits<uint64_t>::max();
    return work>limit-held ? limit : held+work;
}
// The device threads a launch starts: what the queue counts as its work.
inline uint64_t launch_work(const fort_scope_kernel_v1 &kernel) {
    uint64_t threads = 1;
    for (const uint32_t extent : {kernel.grid[0],kernel.grid[1],kernel.grid[2],
                                  kernel.block[0],kernel.block[1],kernel.block[2]}) {
        if (extent && threads > std::numeric_limits<uint64_t>::max()/extent) return std::numeric_limits<uint64_t>::max();
        threads *= extent;
    }
    return threads;
}
using LaunchBatch = std::vector<const QueuedTask *>;
// One residency: the device copies of the registered buffers, their coherence
// and exact completion dependencies, the external workspace claimed in its
// budget, and the queue of the work that runs in it.
struct Context {
    explicit Context(int ordinal) : device(ordinal) {
        stats.version = FORT_SCOPE_ABI_VERSION;
        queue_enabled = read_switch("FORT_SCOPE_GRAPH_QUEUE",true);
        queue_work_limit = read_count("FORT_SCOPE_GRAPH_QUEUE_WORK",queue_work_limit);
        // Validate at creation. trace_enabled() reads the switch again for each trace.
        (void)read_switch("FORT_RUNTIME_TRACE",false);
    }
    int device;
    fort_scope_t handle = 0;
    fort_scope_trace_state_v1 provenance{};
    bool ready = false, pending = false, poisoned = false, closed = false;
    bool budget_warned = false;
    size_t device_budget = std::numeric_limits<size_t>::max();
    std::mutex mutex;
    std::unordered_map<fort_buffer_t, std::unique_ptr<Buffer>> buffers;
    std::unordered_map<uint64_t, fort_buffer_t> identities;
    std::unordered_map<uint64_t, size_t> workspaces;
    size_t workspace_bytes = 0;
    fort_scope_stats_v2 stats{};
    bool queue_enabled;
    uint64_t residency_clock = 0, submissions_prepared = 0, reservations = 0;
    // Advances at every write the context accepts; the buffer written takes its value as its write version.
    uint64_t write_clock = 0;
    std::vector<std::unique_ptr<QueuedTask>> commands;
    // Device threads of the queued launches, and how many the queue holds back at most. A queue saves
    // host time per launch, but the device waits for what is held back: once that is more than a
    // moment of device work it is submitted. Zero holds back any amount.
    uint64_t queued_work = 0, queue_work_limit = uint64_t{1} << 18;
    // Section lists repeat from one call of an entry to the next. Parsing
    // normalizes them with the region algebra, so each distinct list of each
    // array shape is parsed once.
    struct ParsedAccess { std::vector<size_t> key; std::shared_ptr<const Effects> effects; };
    std::unordered_map<uint64_t,std::vector<ParsedAccess>> parsed_accesses;
    size_t parsed_access_count = 0;
    std::vector<size_t> parsed_access_key;
    std::unordered_map<uint64_t,std::vector<LaunchPlan>> launch_plans;
    size_t launch_plan_count = 0;
    std::vector<size_t> launch_plan_key;
    std::vector<Buffer *> unfenced_upload_buffers;
    std::deque<std::shared_ptr<Completion>> completions;
    std::weak_ptr<Completion> tail_completion;
    BackendResources backend;
};
void drain_accesses(Context &c,const fort_scope_plan_binding *bindings,size_t count);
void drain_resources(Context &c,const fort_buffer_t *buffers,size_t count);
void flush_commands(Context &c,const std::vector<bool> *selected=nullptr,bool conflict=false);
void reserve_devices(Context &c,const fort_buffer_t *handles,size_t count,void **devices=nullptr);
// The context accepts a write to the buffer: one that is about to run, or that queued work will make.
void note_write(Context &c,Buffer &b) noexcept {
    b.written=++c.write_clock;
}
// The buffer's values are dead and the context forgets them, which is a write to it.
void forget_values(Context &c,Buffer &b) {
    b.state = {};
    changed(b);
    note_write(c,b);
}
void touch_device(Context &c,Buffer &b) noexcept {
    if (c.residency_clock==std::numeric_limits<uint64_t>::max()) {
        for (auto &entry : c.buffers) entry.second->last_device_use=0;
        c.residency_clock=0;
    }
    b.last_device_use=++c.residency_clock;
}
std::mutex registry_mutex;
std::mutex trace_mutex;
std::unordered_map<fort_scope_t, std::shared_ptr<Context>> contexts;
uint64_t next_token = 1;
uint64_t token() {
    std::lock_guard<std::mutex> lock(registry_mutex);
    require(next_token < std::numeric_limits<int64_t>::max(), FORT_SCOPE_RESOURCE, "scope token range exhausted");
    return next_token++;
}
std::shared_ptr<Context> lookup(fort_scope_t handle) {
    std::lock_guard<std::mutex> lock(registry_mutex);
    auto found = contexts.find(handle);
    require(found != contexts.end(), FORT_SCOPE_STALE, "invalid or stale scope handle");
    return found->second;
}
Buffer &buffer(Context &c, fort_buffer_t handle) {
    auto found = c.buffers.find(handle);
    require(found != c.buffers.end(), FORT_SCOPE_STALE, "invalid, foreign, or stale buffer handle");
    return *found->second;
}
uint64_t buffer_bit(fort_buffer_t handle) noexcept {
    return uint64_t(1) << (handle%64);
}
bool trace_enabled() noexcept {
    const char *enabled = std::getenv("FORT_RUNTIME_TRACE");
    return enabled && !std::strcmp(enabled, "1");
}
void trace_id(char (&destination)[65], const char *source) noexcept {
    if (!source) { destination[0] = '\0'; return; }
    bool valid = true;
    size_t length = 0;
    while (length < 65 && source[length]) {
        const char c = source[length++];
        valid = valid && ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
    }
    destination[0] = '\0';
    if (valid && length == 64) {
        std::memcpy(destination, source, 64);
        destination[64] = '\0';
    }
}
void trace(const Context &c, const char *operation, const Buffer *b = nullptr, size_t bytes = 0,
           const fort_scope_trace_state_v1 *position=nullptr) noexcept {
    if (!trace_enabled()) return;
    try {
        std::lock_guard<std::mutex> lock(trace_mutex);
        std::cerr << "FORT_SCOPED " << operation;
        if (b) std::cerr << " buffer=" << b->identity << " generation=" << b->generation;
        std::cerr << " bytes=" << bytes << " provenance_version=1 context=" << c.handle;
        if (b) std::cerr << " buffer_handle=" << b->handle;
        const auto &p = position ? *position : c.provenance;
        std::cerr << " routine=" << (p.routine[0] ? p.routine : "unknown")
                  << " implementation=" << (p.implementation[0] ? p.implementation : "unknown");
        std::cerr << '\n';
    } catch (...) {} // Reporting must never change numerical success.
}
void initialize(Context &c);
void mark_context_pending(Context &c) noexcept;
void release(Context &c, Buffer &b);
void seal_uploads(Context &c);

bool wait_available() noexcept { return !injected("FORT_SCOPE_TEST_FAIL_WAIT"); }
void check_wait(Context &c) {
    if (!wait_available()) {
        c.poisoned = true;
        throw Error(FORT_SCOPE_EXECUTION,"injected execution completion failure");
    }
}

#ifdef FORT_SCOPE_CPU_TEST
// Host copies and explicit completions make the reference backend deterministic.
struct Backend {
    static inline std::atomic<size_t> reference_bytes{0};
    struct DeviceGuard { explicit DeviceGuard(Context &) {} };
    static void create(Context &) {}
    static size_t budget(int) { return std::numeric_limits<size_t>::max(); }
    static void *stream(Context &) { return nullptr; }
    static void enter(Context &, int &previous) { previous=0; }
    static void leave(Context &, int) {}
    static void allocate(Context &, Buffer &b) {
        require(!injected("FORT_SCOPE_TEST_FAIL_ALLOC"), FORT_SCOPE_RESOURCE, "injected device allocation failure");
        b.device = std::malloc(b.bytes);
        require(b.device, FORT_SCOPE_RESOURCE, "device reference allocation failed");
        // New memory often holds zeros, which would hide that a value never came to the device.
        std::memset(b.device, 0x7f, b.bytes);
        reference_bytes += b.bytes;
    }
    static void release_device(Context &, Buffer &b) {
        std::free(b.device);
        reference_bytes -= b.bytes;
    }
    static void copy(Context &, const fort_physical::CopyOperation &op, char *to, const char *from, bool) {
        const size_t slice = op.pitch*op.physical_height;
        for (size_t z=0; z<op.depth; ++z)
            for (size_t y=0; y<op.height; ++y)
                std::memcpy(to+z*slice+y*op.pitch, from+z*slice+y*op.pitch, op.width);
    }
    static void record(Context &, Completion &) {}
    static bool query(Context &, Completion &) { return false; }
    static void recycle(Context &, Completion &) noexcept {}
    static void synchronize(Context &, Completion &) {}
    static void wait_stream(Context &c) {
        check_wait(c);
    }
    static void before_enqueue(Context &) {}
#ifdef FORT_SCOPE_CPU_KERNELS
    template<class Prepare>
    static void launch(Context &c, const LaunchBatch &tasks, Prepare prepare) {
        // A kernel gets its arguments, grid and block, and is done when it returns.
        using Kernel = void (*)(void *const *, const uint32_t *, const uint32_t *);
        prepare();
        seal_uploads(c);
        initialize(c);
        const fort_scope_trace_state_v1 unknown{};
        for (const auto *task : tasks) {
            const auto &kernel=task->kernel;
            reinterpret_cast<Kernel>(const_cast<void *>(kernel.function))(kernel.arguments,kernel.grid,kernel.block);
            ++c.stats.launches; ++c.stats.direct_kernels; mark_context_pending(c);
            trace(c,"launch",nullptr,0,task->provenance ? task->provenance.get() : &unknown);
        }
        ++c.stats.direct_submissions;
    }
#else
    template<class Prepare>
    static void launch(Context &, const LaunchBatch &, Prepare) {
        // Decline before reserving buffers or submitting uploads.
        throw Error(FORT_SCOPE_RESOURCE,"CUDA launches unavailable in the CPU reference backend");
    }
#endif
    static bool ordered_release(Context &) { return false; }
    static void close(Context &) {}
    static bool dispose_device(Context &c) noexcept {
        const bool settled = wait_available();
        for (auto &entry : c.buffers) release(c, *entry.second);
        return settled;
    }
};
#else
void cuda_check(Context &c, cudaError_t status, bool allocation = false) {
    if (status == cudaSuccess) return;
    // No numerical work can have run in a context without an initialized
    // stream. An unavailable device at this point permits native continuation.
    // The same errors after initialization are execution failures: replaying
    // earlier operations would be unsafe.
    if (!c.ready && (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
                     status == cudaErrorInvalidDevice || status == cudaErrorInitializationError)) {
        throw Error(FORT_SCOPE_RESOURCE, cudaGetErrorString(status));
    }
    if (allocation && status == cudaErrorMemoryAllocation)
    {
        const auto pending = cudaGetLastError();
        if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) {
            c.poisoned = true;
            throw Error(FORT_SCOPE_EXECUTION, cudaGetErrorString(pending));
        }
        throw Error(FORT_SCOPE_RESOURCE, cudaGetErrorString(status));
    }
    c.poisoned = true;
    throw Error(FORT_SCOPE_EXECUTION, cudaGetErrorString(status));
}

// Callers differ in how they handle selection and restoration errors. The
// public enter/leave pair explicitly sets the device even if it is unchanged.
struct Backend {
    static cudaError_t select_device(int device, int &previous, bool force=false) noexcept {
        const auto status=cudaGetDevice(&previous);
        if (status!=cudaSuccess || (!force && previous==device)) return status;
        return cudaSetDevice(device);
    }
    static cudaError_t restore_device(int device, int previous, bool force=false) noexcept {
        return force || previous!=device ? cudaSetDevice(previous) : cudaSuccess;
    }
    struct DeviceGuard {
        Context &context;
        int previous=0;
        explicit DeviceGuard(Context &c) : context(c) {
            cuda_check(c,select_device(c.device,previous));
        }
        ~DeviceGuard() {
            if (restore_device(context.device,previous)!=cudaSuccess) context.poisoned=true;
        }
    };
    static void enter(Context &c, int &previous) { cuda_check(c,select_device(c.device,previous,true)); }
    static void leave(Context &c, int previous) { cuda_check(c,restore_device(c.device,previous,true)); }
    static void *stream(Context &c) { return c.backend.stream; }
    static void create(Context &c) {
        DeviceGuard guard(c);
        const auto status = fort_scoped::cuda_resources::create(c.device,c.backend);
        c.ready = c.backend.stream != nullptr; // Own partial initialization even on failure.
        cuda_check(c,status,true);
    }
    static size_t budget(int device) {
        int previous=0;
        size_t free_bytes=0,total_bytes=0;
        auto failed=[](cudaError_t status) {
            if(status!=cudaSuccess) throw Error(FORT_SCOPE_RESOURCE,cudaGetErrorString(status));
        };
        failed(select_device(device,previous));
        const auto status=cudaMemGetInfo(&free_bytes,&total_bytes);
        failed(restore_device(device,previous));
        failed(status);
        // Leave the driver and library plans a sixteenth of the device, at least 512 MiB.
        const size_t reserve=std::max<size_t>(total_bytes/16,size_t(512)<<20);
        require(free_bytes>reserve,FORT_SCOPE_RESOURCE,"the device has no free memory for a residency domain");
        return free_bytes-reserve;
    }
    static void allocate(Context &c, Buffer &b) {
        DeviceGuard guard(c);
        if (c.backend.pool) cuda_check(c, cudaMallocFromPoolAsync(&b.device, b.bytes, c.backend.pool, c.backend.stream), true);
        else cuda_check(c, cudaMalloc(&b.device, b.bytes), true);
        mark_context_pending(c);
    }
    static void release_device(Context &c, Buffer &b) {
        DeviceGuard guard(c);
        if (c.backend.pool) { cuda_check(c, cudaFreeAsync(b.device, c.backend.stream)); mark_context_pending(c); }
        else cuda_check(c, cudaFree(b.device));
    }
    static void copy(Context &c, const fort_physical::CopyOperation &op, char *to, const char *from, bool upload) {
        const auto direction = upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        if (op.depth == 1) {
            if (op.height == 1 || op.pitch == op.width)
                cuda_check(c, cudaMemcpyAsync(to, from, op.width*op.height, direction, c.backend.stream));
            else cuda_check(c, cudaMemcpy2DAsync(to, op.pitch, from, op.pitch, op.width, op.height, direction, c.backend.stream));
        } else if (op.pitch == op.width && op.height == op.physical_height) {
            cuda_check(c, cudaMemcpyAsync(to, from, op.width*op.height*op.depth, direction, c.backend.stream));
        } else if (op.pitch == op.width) {
            cuda_check(c, cudaMemcpy2DAsync(to, op.pitch*op.physical_height, from, op.pitch*op.physical_height, op.width*op.height, op.depth, direction, c.backend.stream));
        } else {
            cudaMemcpy3DParms parameters{};
            parameters.srcPtr = make_cudaPitchedPtr(const_cast<char *>(from), op.pitch, op.pitch, op.physical_height);
            parameters.dstPtr = make_cudaPitchedPtr(to, op.pitch, op.pitch, op.physical_height);
            parameters.extent = make_cudaExtent(op.width, op.height, op.depth);
            parameters.kind = direction;
            cuda_check(c, cudaMemcpy3DAsync(&parameters, c.backend.stream));
        }
    }
    static void record(Context &c, Completion &completion) {
        DeviceGuard guard(c);
        if (c.backend.available_completion_events.empty()) {
            c.backend.completion_events.reserve(c.backend.completion_events.size()+1);
            c.backend.available_completion_events.reserve(c.backend.completion_events.size()+1);
            cuda_check(c,cudaEventCreateWithFlags(&completion.event,cudaEventDisableTiming),true);
            c.backend.completion_events.push_back(completion.event);
            ++c.stats.created_events;
        } else {
            completion.event = c.backend.available_completion_events.back();
            c.backend.available_completion_events.pop_back();
            ++c.stats.reused_events;
        }
        cuda_check(c,cudaEventRecord(completion.event,c.backend.stream));
    }
    static bool query(Context &c, Completion &completion) {
        DeviceGuard guard(c);
        ++c.stats.event_queries;
        const auto status = cudaEventQuery(completion.event);
        if (status == cudaErrorNotReady) return false;
        cuda_check(c,status);
        return true;
    }
    static void recycle(Context &c, Completion &completion) noexcept {
        if (completion.event) {
            // Capacity is reserved before event creation, so completion never
            // allocates while reclaiming a borrowed-memory dependency.
            c.backend.available_completion_events.push_back(completion.event);
            completion.event = nullptr;
        }
    }
    static void synchronize(Context &c, Completion &completion) {
        DeviceGuard guard(c);
        cuda_check(c,cudaEventSynchronize(completion.event));
    }
    static void wait_stream(Context &c) {
        DeviceGuard guard(c);
        cuda_check(c, cudaStreamSynchronize(c.backend.stream));
    }
    static void before_enqueue(Context &c) { initialize(c); }
    template<class Prepare>
    static void launch(Context &c, const LaunchBatch &tasks, Prepare prepare) {
        prepare();
        seal_uploads(c);
        initialize(c);
        DeviceGuard guard(c);
        const fort_scope_trace_state_v1 unknown{};
        for (const auto *task : tasks) {
            const auto &kernel=task->kernel;
            cuda_check(c,cudaLaunchKernel(kernel.function,dim3(kernel.grid[0],kernel.grid[1],kernel.grid[2]),
                dim3(kernel.block[0],kernel.block[1],kernel.block[2]),const_cast<void **>(kernel.arguments),kernel.shared_bytes,c.backend.stream));
            ++c.stats.launches; ++c.stats.direct_kernels; mark_context_pending(c);
            trace(c,"launch",nullptr,0,task->provenance ? task->provenance.get() : &unknown);
        }
        ++c.stats.direct_submissions;
    }
    static bool ordered_release(Context &c) { return c.backend.pool != nullptr; }
    // Destroy the completion events, the pool and the stream of a context whose device is selected.
    // Each goes even where another fails to; returns the first failure.
    static cudaError_t free_device_resources(Context &c) noexcept {
        cudaError_t status = cudaSuccess;
        for (auto &event : c.backend.completion_events) {
            const auto next = event ? cudaEventDestroy(event) : cudaSuccess;
            if (status == cudaSuccess) status = next;
            event = nullptr;
        }
        c.backend.completion_events.clear(); c.backend.available_completion_events.clear();
        const auto next = fort_scoped::cuda_resources::destroy(c.backend);
        return status == cudaSuccess ? next : status;
    }
    static void close(Context &c) {
        if (c.ready) {
            DeviceGuard guard(c);
            cuda_check(c, free_device_resources(c));
            c.ready = false;
        }
    }
    static bool dispose_device(Context &c) noexcept {
        if (!c.ready) return true;
        int previous = c.device;
        const bool selected = select_device(c.device,previous)==cudaSuccess;
        const bool settled = wait_available() && cudaStreamSynchronize(c.backend.stream)==cudaSuccess;
        for (auto &entry : c.buffers) {
            auto &b = *entry.second;
            if (!b.device) continue;
            (void)cudaFree(b.device);
            b.device = nullptr; c.stats.allocated_bytes -= b.bytes;
        }
        (void)free_device_resources(c);
        if (selected) (void)restore_device(c.device,previous);
        // A failure to free is not left for the caller's next CUDA call to report.
        (void)cudaGetLastError();
        return settled;
    }
};
#endif
void initialize(Context &c) {
    if (c.ready) return;
    Backend::create(c);
    c.ready = true;
    trace(c, "initialize");
}
void mark_context_pending(Context &c) noexcept {
    c.pending = true;
    c.tail_completion.reset();
}
void complete_through(Context &c, std::shared_ptr<Completion> target) noexcept {
    if (c.tail_completion.lock() == target) {
        c.pending = false;c.tail_completion.reset();
    }
    while (!c.completions.empty()) {
        auto completion = c.completions.front();
        c.completions.pop_front();
        completion->complete = true;
        Backend::recycle(c,*completion);
        if (completion == target) break;
    }
}
void complete_all(Context &c) noexcept {
    if (!c.completions.empty()) complete_through(c,c.completions.back());
    for (auto *b : c.unfenced_upload_buffers) b->unfenced_uploads.clear();
    c.unfenced_upload_buffers.clear();
    c.tail_completion.reset();
}
bool completion_ready(Context &c, std::shared_ptr<Completion> completion) {
    if (completion->complete) return true;
    if (!Backend::query(c,*completion)) return false;
    complete_through(c,completion);
    return true;
}
std::shared_ptr<Completion> record_completion(Context &c) {
    if (injected("FORT_SCOPE_TEST_FAIL_EVENT")) throw std::bad_alloc();
    auto completion = std::make_shared<Completion>();
    c.completions.push_back(completion);
    try {
        Backend::record(c,*completion);
        ++c.stats.event_records;
        c.tail_completion = completion;
        return completion;
    } catch (...) {
        c.completions.pop_back();
        throw;
    }
}
void note_upload_reader(Context &c, Buffer &b, const Box &box) {
    Budget budget;
    Region updated;
    try { updated = unite(b.unfenced_uploads,{box},budget); }
    catch (const Fragmented &) { updated = {b.full()}; }
    if (b.unfenced_uploads.empty()) c.unfenced_upload_buffers.push_back(&b);
    b.unfenced_uploads = std::move(updated);
}
void wait(Context &c);
// A missing event cannot leave borrowed memory in use without a completion.
std::shared_ptr<Completion> record_or_wait(Context &c) {
    try { return record_completion(c); }
    catch (const Error &error) { if (error.status != FORT_SCOPE_RESOURCE) throw; }
    catch (const std::bad_alloc &) {}
    wait(c);
    return {};
}
void seal_uploads(Context &c) {
    if (c.unfenced_upload_buffers.empty()) return;
    // Reclaim completed prefix events; later completion on this stream also
    // proves earlier DMA readers have finished.
    while (!c.completions.empty() && completion_ready(c,c.completions.front())) {}
    for (auto *b : c.unfenced_upload_buffers) {
        b->upload_readers.erase(std::remove_if(b->upload_readers.begin(),b->upload_readers.end(),
            [](const auto &reader) { return reader.completion->complete; }),b->upload_readers.end());
        b->upload_readers.reserve(b->upload_readers.size()+1);
    }
    auto completion = record_or_wait(c);
    if (!completion) return;
    for (auto *b : c.unfenced_upload_buffers) {
        b->upload_readers.push_back({std::move(b->unfenced_uploads),completion});
        b->unfenced_uploads.clear();
    }
    c.unfenced_upload_buffers.clear();
}
void wait_completion(Context &c, std::shared_ptr<Completion> completion) {
    if (completion->complete) return;
    check_wait(c);
    if (completion_ready(c,completion)) return;
    Backend::synchronize(c,*completion);
    ++c.stats.waits; ++c.stats.event_waits;
    complete_through(c,completion);
    trace(c,"wait");
}
// Said once per domain: from here on the run pays for a budget that is too small.
void budget_warning(Context &c,const char *consequence) noexcept {
    if (c.budget_warned) return;
    c.budget_warned=true;
    try {
        std::lock_guard<std::mutex> lock(trace_mutex);
        std::cerr << "Resident domain: the arrays in use exceed the device budget of " << c.device_budget
                  << " bytes; " << consequence << '.' << std::endl;
    } catch (...) {}
}
size_t field_budget(const Context &c) {
    require(c.workspace_bytes <= c.device_budget, FORT_SCOPE_STATE, "workspace exceeds scope budget");
    return c.device_budget-c.workspace_bytes;
}
void allocate(Context &c, Buffer &b) {
    if (b.device || !b.bytes) return;
    const auto budget = field_budget(c);
    require(c.stats.allocated_bytes <= budget && b.bytes <= budget-c.stats.allocated_bytes,
            FORT_SCOPE_RESOURCE, "full-layout device allocation exceeds the declared scope budget");
    const char *fail_after = injected("FORT_SCOPE_TEST_FAIL_ALLOC_AFTER");
    require(!fail_after || c.stats.allocations < std::strtoull(fail_after, nullptr, 10),
            FORT_SCOPE_RESOURCE, "injected pre-operation allocation failure");
    initialize(c);
    Backend::allocate(c,b);
    ++c.stats.allocations;
    c.stats.allocated_bytes += b.bytes;
    c.stats.peak_device_bytes = std::max(c.stats.allocated_bytes, c.stats.peak_device_bytes);
    trace(c, "allocate", &b, b.bytes);
}
void wait(Context &c) {
    if (!c.pending) { complete_all(c); return; }
    Backend::wait_stream(c);
    c.pending = false;
    complete_all(c);
    ++c.stats.waits; ++c.stats.stream_waits;
    trace(c, "wait");
}
void statistics_trace(const Context &c) noexcept {
    if (!trace_enabled()) return;
    try {
        std::ostringstream record;
        record.imbue(std::locale::classic());
        record.exceptions(std::ios::badbit | std::ios::failbit);
        const auto &s=c.stats;
        record << "FORT_SCOPED evidence {\"schema_version\":1,\"context\":" << c.handle
               << ",\"event\":\"statistics\",\"stats_version\":" << s.version << ",\"complete\":true"
               << ",\"queue_enabled\":" << int(c.queue_enabled) << ",\"graphs_enabled\":0"
               << ",\"device_budget\":" << c.device_budget;
#define COUNTER(name) record << ",\"" #name "\":" << s.name
        COUNTER(uploads); COUNTER(downloads); COUNTER(upload_bytes); COUNTER(download_bytes);
        COUNTER(allocations); COUNTER(allocated_bytes); COUNTER(peak_device_bytes);
        COUNTER(launches); COUNTER(waits); COUNTER(reconciliations);
        COUNTER(event_records); COUNTER(event_queries); COUNTER(event_waits); COUNTER(stream_waits);
        COUNTER(created_events); COUNTER(reused_events); COUNTER(independent_host_tasks);
        COUNTER(reserve_batches); COUNTER(requested_resources); COUNTER(reuse_hits);
        COUNTER(evictions); COUNTER(evicted_bytes); COUNTER(dirty_evictions); COUNTER(dirty_download_bytes); COUNTER(pressure_flushes);
        COUNTER(creations); COUNTER(instantiations); COUNTER(rebuilds); COUNTER(graph_submissions); COUNTER(replays);
        COUNTER(parameter_updates); COUNTER(logical_kernels); COUNTER(live_graphs); COUNTER(destructions);
        COUNTER(accepted_tasks); COUNTER(queue_submissions); COUNTER(conflict_flushes); COUNTER(explicit_flushes);
        COUNTER(pending_tasks); COUNTER(peak_pending_tasks); COUNTER(copied_argument_bytes);
        COUNTER(direct_submissions); COUNTER(direct_kernels); COUNTER(graph_resource_fallbacks);
#undef COUNTER
        record << "}\n";
        const auto line = record.str();
        std::lock_guard<std::mutex> lock(trace_mutex);
        std::cerr.write(line.data(), line.size());
    } catch (...) {}
}
void copy(Context &c, Buffer &b, const Box &box, bool upload) {
    const fort_physical::CopyPlan plan(b.element_bytes, b.extents, box.lo, box.hi);
    require(plan.valid, FORT_SCOPE_ARGUMENT, "invalid physical transfer layout");
    if (!plan.bytes) return;
    allocate(c, b);
    if (upload) note_upload_reader(c,b,box);
    auto *host = static_cast<char *>(b.host), *device = static_cast<char *>(b.device);
    Backend::DeviceGuard guard(c);
    plan.visit([&](const fort_physical::CopyOperation &op) {
        // An operation that cannot be queued, once as many as the variable says are queued.
        if (const char *after = injected("FORT_SCOPE_TEST_FAIL_COPY_AFTER"))
            if (c.stats.uploads + c.stats.downloads >= std::strtoull(after, nullptr, 10)) throw std::bad_alloc();
        auto *to = upload ? device+op.offset : host+op.offset;
        const auto *from = upload ? host+op.offset : device+op.offset;
        Backend::copy(c,op,to,from,upload);
        if (upload) ++c.stats.uploads; else ++c.stats.downloads;
        // A wait from here on waits for the operation, also where the next one fails.
        mark_context_pending(c);
        return true;
    });
    if (upload) c.stats.upload_bytes += plan.bytes; else c.stats.download_bytes += plan.bytes;
    trace(c, upload ? "upload" : "download", &b, plan.bytes);
}
void copy_region(Context &c, Buffer &b, const Region &parts, bool upload) {
    for (const auto &part : parts) copy(c,b,part,upload);
}
Region sections(const Buffer &b, const fort_scope_section *data, size_t count, bool full) {
    require(count <= rectangle_limit && (!count || data), FORT_SCOPE_ARGUMENT, "section list exceeds the bounded interface");
    Region result;
    if (full && !empty(b.full())) result.push_back(b.full());
    Budget budget;
    for (size_t i=0; i<count; ++i) {
        require(data[i].lower && data[i].upper, FORT_SCOPE_ARGUMENT, "missing section coordinates");
        Box box;
        for (size_t k=0; k<b.extents.size(); ++k) {
            auto lo = data[i].lower[k], hi = data[i].upper[k];
            require(lo <= hi && hi <= b.extents[k], FORT_SCOPE_ARGUMENT, "section outside physical array bounds");
            box.lo.push_back(lo); box.hi.push_back(hi);
        }
        if (empty(box)) continue;
        // The first rectangle is its own normalized union.
        if (result.empty()) result.push_back(box);
        else result = unite(std::move(result), {box}, budget);
    }
    return result;
}
Effects effects(const Buffer &b, const fort_scope_access *access) {
    require(access && !(access->flags & ~7U), FORT_SCOPE_ARGUMENT, "invalid access descriptor");
    Effects e{sections(b, access->reads, access->read_count, access->flags & FORT_SCOPE_READ_ALL),
              sections(b, access->writes, access->write_count, access->flags & FORT_SCOPE_WRITE_ALL),
              sections(b, access->overwrites, access->overwrite_count, access->flags & FORT_SCOPE_OVERWRITE_ALL)};
    Budget budget;
    require(difference(e.overwrites, e.writes, budget).empty(), FORT_SCOPE_ARGUMENT, "must-overwrite exceeds may-write sections");
    return e;
}
// Append the words of an access to an array of this rank: equal words, equal access. False for a list that
// cannot be read as words: it takes the parser's own diagnostics.
bool access_words(std::vector<size_t> &key, size_t rank, const fort_scope_access *access) {
    if (!access || (access->flags & ~7U)) return false;
    key.push_back(access->flags);
    const std::pair<const fort_scope_section *,size_t> lists[] = {
        {access->reads,access->read_count},{access->writes,access->write_count},
        {access->overwrites,access->overwrite_count}};
    for (const auto &list : lists) {
        if (list.second > rectangle_limit || (list.second && !list.first)) return false;
        key.push_back(list.second);
        for (size_t i=0; i<list.second; ++i) {
            if (!list.first[i].lower || !list.first[i].upper) return false;
            key.insert(key.end(),list.first[i].lower,list.first[i].lower+rank);
            key.insert(key.end(),list.first[i].upper,list.first[i].upper+rank);
        }
    }
    return true;
}
constexpr uint64_t fnv_offset = 1469598103934665603ULL;
uint64_t hash_word(uint64_t hash, uint64_t word) noexcept {
    return (hash^word)*1099511628211ULL;
}
uint64_t hash_words(const std::vector<size_t> &key) noexcept {
    uint64_t hash = fnv_offset;
    for (const auto word : key) hash = hash_word(hash,word);
    return hash;
}
std::shared_ptr<const Effects> parsed_effects(Context &c, const Buffer &b, const fort_scope_access *access) {
    auto &key = c.parsed_access_key;
    key.clear();
    key.push_back(b.extents.size());
    key.insert(key.end(),b.extents.begin(),b.extents.end());
    if (!access_words(key,b.extents.size(),access)) return std::make_shared<const Effects>(effects(b,access));
    const uint64_t hash = hash_words(key);
    const auto found = c.parsed_accesses.find(hash);
    if (found != c.parsed_accesses.end())
        for (const auto &entry : found->second) if (entry.key == key) return entry.effects;
    // A list that the checks reject throws here, before anything of it is kept.
    auto parsed = std::make_shared<const Effects>(effects(b,access));
    if (c.parsed_access_count >= 4096) {
        // Queued commands keep the lists they use alive.
        c.parsed_accesses.clear(); c.parsed_access_count = 0;
    }
    c.parsed_accesses[hash].push_back({key,parsed});
    ++c.parsed_access_count;
    return parsed;
}
void ensure_physical(Context &c, Buffer &b, const Region &requested) {
    if (requested.empty()) return;
    Budget budget;
    auto &host = b.state.host_current;
    try {
        const auto missing = difference(requested, host, budget);
        auto updated = unite(host, missing, budget);
        copy_region(c, b, missing, false);
        host = std::move(updated);
    } catch (const Fragmented &) {
        // Reconcile from exact device rectangles, never a stale enclosing box.
        copy_region(c, b, b.state.device_current, false);
        wait(c);
        host = requested;
        ++c.stats.reconciliations;
        trace(c, "reconcile_host", &b);
    }
    changed(b);
}
struct AccessPreparation {
    Buffer *resource;
    AccessState state;
    Prepared prepared;
    std::vector<Region> copies;
    Region writes;
    bool reconciled = false;
};
enum class AccessContract { Defined, OriginalHost };
AccessPreparation prepare_state(Buffer *resource, const AccessState &b, const Effects &e, Side side,
                                AccessContract contract=AccessContract::Defined) {
    AccessPreparation result{resource, b, {}, {}, e.writes, false};
    // Simulate the complete acquisition against private metadata. In
    // particular, a later undefined read or invalid binding cannot publish an
    // earlier buffer or leave a write prepared for work that never ran.
    auto ensure_state = [&](Region requested) {
        if (requested.empty()) return;
        Budget budget;
        if (contract==AccessContract::OriginalHost) {
            // Synchronize only tracked physical values. A may-read envelope
            // is not evidence that every cell is read or even initialized.
            // Keep physical versions surviving a semantic definition kill.
            requested = fort_scoped::coherence::tracked_accesses(b, requested);
        } else {
            require(difference(requested, result.state.initialized, budget).empty(), FORT_SCOPE_UNINITIALIZED,
                    "access reads an uninitialized section");
        }
        auto &chosen = current(result.state,side);
        auto missing = difference(requested, chosen, budget);
        // Uniting nothing only normalizes; do that in place.
        if (missing.empty()) { coalesce(chosen); return; }
        auto updated = unite(chosen, missing, budget);
        result.copies.push_back(std::move(missing));
        chosen = std::move(updated);
    };
    auto compute = [&]() {
        Budget budget;
        const auto preserve = difference(e.writes, e.overwrites, budget);
        ensure_state(e.reads);
        ensure_state(preserve);
        if (contract==AccessContract::OriginalHost)
            return fort_scoped::coherence::prepare_original_host(result.state, e);
        return prepare(result.state, e, side);
    };
    try { result.prepared = compute(); }
    catch (const Fragmented &) {
        result.state = b;
        result.copies.clear();
        const auto &other = opposite(result.state,side);
        if (!other.empty()) result.copies.push_back(other);
        current(result.state,side) = physical_values(b);
        result.reconciled = true;
        try { result.prepared = compute(); }
        catch (const Fragmented &) {
            // A write can split the opposite mirror beyond its metadata
            // budget. Only that case may drop the redundant mirror; a
            // read-only reconciliation always retains its original source.
            if (e.writes.empty()) throw;
            opposite(result.state,side).clear();
            result.prepared = compute();
        }
    }
    return result;
}
AccessPreparation prepare_access(Buffer &b, const fort_scope_access *access, bool device,
                                 AccessContract contract=AccessContract::Defined) {
    auto e = effects(b,access);
    require(contract!=AccessContract::OriginalHost || !device, FORT_SCOPE_ARGUMENT,
            "original host access cannot acquire device pointers");
    require(!b.prepared, FORT_SCOPE_STATE, "buffer access already prepared");
    return prepare_state(&b,b.state,e,device ? Side::Device : Side::Host,contract);
}
// Run queue, which queues downloads into memory that the caller lends.
// Where it fails, the downloads it queued finish before the failure is reported, so that no later host access
// overtakes them: no completion follows them.
// A wait that fails reports an execution failure instead, and the context then replays nothing.
template<class Queue> void settle_downloads_on_failure(Context &c, Queue &&queue) {
    const auto downloads=c.stats.downloads;
    try { queue(); }
    catch (...) {
        if (c.stats.downloads!=downloads) wait(c);
        throw;
    }
}
void acquire_prepared_accesses(Context &c, std::vector<AccessPreparation> &prepared,
                               bool device, void **devices) {
    const size_t count=prepared.size();
    settle_downloads_on_failure(c, [&]() {
        for (auto &item : prepared)
            for (const auto &parts : item.copies) copy_region(c, *item.resource, parts, device);
        seal_uploads(c);
    });
    if (!device && count) {
        const bool downloads = std::any_of(prepared.begin(),prepared.end(),[](const auto &item) {
            return !item.copies.empty();
        });
        if (downloads && c.pending) {
            // All downloads for this host task are queued before its one
            // completion. Later unrelated GPU work is outside this event.
            if (auto event = record_or_wait(c)) wait_completion(c,std::move(event));
        } else {
            std::unordered_set<const Completion *> needed;
            for (auto &item : prepared) {
                if (item.writes.empty()) continue;
                for (const auto &reader : item.resource->upload_readers)
                    if (overlaps(item.writes,reader.sections) && !completion_ready(c,reader.completion))
                        needed.insert(reader.completion.get());
            }
            std::shared_ptr<Completion> latest;
            for (auto i=c.completions.rbegin(); i!=c.completions.rend(); ++i)
                if (needed.count(i->get())) { latest=*i; break; }
            if (latest) wait_completion(c,std::move(latest));
            else if (!downloads) ++c.stats.independent_host_tasks;
        }
    }
    for (size_t i=0; i<count; ++i) {
        auto &item = prepared[i];
        auto &b = *item.resource;
        b.state = std::move(item.state);
        changed(b);
        if (!item.writes.empty()) note_write(c,b);
        b.prepared = std::move(item.prepared);
        if (item.reconciled) {
            ++c.stats.reconciliations;
            trace(c, device ? "reconcile_device" : "reconcile_host", &b);
        }
        if (device) devices[i] = b.device;
    }
}
void begin_accesses(Context &c, const fort_scope_plan_binding *bindings, size_t count,
                    bool device, void **devices, AccessContract contract=AccessContract::Defined) {
    require(!count || bindings, FORT_SCOPE_ARGUMENT, "missing task access bindings");
    require(!device || !count || devices, FORT_SCOPE_ARGUMENT, "missing device pointer outputs");
    drain_accesses(c,bindings,count);
    std::vector<AccessPreparation> prepared;
    prepared.reserve(count);
    std::unordered_set<fort_buffer_t> seen;
    for (size_t i=0; i<count; ++i) {
        require(seen.insert(bindings[i].buffer).second, FORT_SCOPE_ALIAS,
                "task access bindings repeat a canonical buffer");
        prepared.push_back(prepare_access(buffer(c, bindings[i].buffer), &bindings[i].access, device, contract));
    }
    if (device) {
        std::vector<fort_buffer_t> handles;
        handles.reserve(count);
        for (const auto &item : prepared) handles.push_back(item.resource->handle);
        const auto queued = c.commands.size();
        reserve_devices(c,handles.data(),handles.size());
        // Pressure may submit otherwise independent queued sections of a
        // requested root. Preserve those newly materialized versions too.
        if (queued!=c.commands.size())
            for (size_t i=0;i<count;++i)
                prepared[i]=prepare_access(buffer(c,bindings[i].buffer),&bindings[i].access,true,contract);
    }
    acquire_prepared_accesses(c,prepared,device,devices);
}
void execute_batch(Context &c, const LaunchBatch &tasks) {
    struct Resource {
        Buffer *actual;
        // What the steps so far make of the buffer's state: none while they change nothing.
        std::optional<AccessState> state;
        std::vector<Region> uploads;
        size_t reconciliations = 0;
    };
    std::vector<Resource> resources;
    const uint64_t submission = ++c.submissions_prepared;
    // Each step sees preceding writes, but none of those definitions become
    // externally visible before the entire group has been submitted safely.
    for (const auto *task : tasks) {
        const auto &task_bindings = task->bindings;
        for (size_t j=0; j<task_bindings.size(); ++j) {
            const auto handle = task_bindings[j].buffer;
            for (size_t k=0; k<j; ++k)
                require(task_bindings[k].buffer != handle,FORT_SCOPE_ALIAS,"queued task repeats a canonical buffer");
            auto &b = *task_bindings[j].resource;
            if (b.submission != submission) {
                require(!b.prepared,FORT_SCOPE_STATE,"queued resource access already prepared");
                b.submission = submission; b.resource = resources.size();
                resources.push_back({&b,std::nullopt,{},0});
            }
            auto &resource = resources[b.resource];
            const Effects &e = *task_bindings[j].effects;
            if (resource.state ? device_effects_keep_state(*resource.state,e) : keeps_state(b,e)) continue;
            if (!resource.state) resource.state = resource.actual->state;
            auto prepared = prepare_state(resource.actual,*resource.state,e,Side::Device);
            for (auto &parts : prepared.copies) {
                Budget budget;
                require(difference(parts,resource.actual->state.host_current,budget).empty(),FORT_SCOPE_STATE,
                        "queued read has no current host source");
                resource.uploads.push_back(std::move(parts));
            }
            *resource.state = std::move(prepared.prepared.after);
            if (prepared.reconciled) ++resource.reconciliations;
        }
    }
    Backend::launch(c,tasks,[&]() {
        std::vector<fort_buffer_t> handles;
        handles.reserve(resources.size());
        for (const auto &resource : resources) handles.push_back(resource.actual->handle);
        reserve_devices(c,handles.data(),handles.size());
        for (auto &resource : resources)
            for (const auto &parts : resource.uploads) copy_region(c,*resource.actual,parts,true);
    });
    for (auto &resource : resources) {
        auto &b = *resource.actual;
        if (resource.state) {
            b.state = std::move(*resource.state);
            changed(b);
        }
        c.stats.reconciliations += resource.reconciliations;
        trace(c,"device_commit",&b);
    }
}
void apply_queued(AccessState &state,const QueuedBinding &binding) {
    if (device_effects_keep_state(state,*binding.effects)) return;
    state=prepare_state(nullptr,state,*binding.effects,Side::Device).prepared.after;
}
// The state the buffer has once the work queued for it has run.
AccessState &after_queue(Context &c,Buffer &b) {
    if (b.after_fresh) return b.after;
    // Assigned in place, which reuses the storage of the regions.
    b.after=b.state;
    const uint64_t bit=buffer_bit(b.handle);
    for (const auto &task : c.commands) if (task->buffers&bit)
        for (const auto &binding : task->bindings) if (binding.buffer==b.handle) apply_queued(b.after,binding);
    b.after_fresh=true;
    return b.after;
}
// The queue takes the task: each buffer's state after the queue now includes it. Work that changes nothing of
// a buffer no queued work changes either is not simulated at all: resident arrays are in that state between
// host accesses. A task that cannot be taken leaves no trace.
void apply_queued(Context &c,QueuedTask &task) {
    size_t taken=0;
    try {
        for (auto &binding : task.bindings) {
            auto &b=*binding.resource;
            binding.changes=b.queued_changes ? !device_effects_keep_state(after_queue(c,b),*binding.effects)
                                             : !keeps_state(b,*binding.effects);
            if (binding.changes) apply_queued(after_queue(c,b),binding);
            ++b.queued; b.queued_changes+=binding.changes; ++taken;
        }
    } catch (...) {
        for (size_t i=0; i<taken; ++i) {
            auto &b=*task.bindings[i].resource;
            --b.queued; b.queued_changes-=task.bindings[i].changes; b.after_fresh=false;
        }
        throw;
    }
}
// The queue gives up the task: submitted, withdrawn or cancelled.
void unqueue(const QueuedTask &task) noexcept {
    for (const auto &binding : task.bindings) {
        auto &b=*binding.resource;
        --b.queued; b.queued_changes-=binding.changes; b.after_fresh=false;
    }
}
// Give up every task that the queue holds: none of them runs.
void drop_queued_commands(Context &c) noexcept {
    for (const auto &task : c.commands) unqueue(*task);
    c.commands.clear(); c.stats.pending_tasks=0; c.queued_work=0;
}
void forget_buffer(Context &c,fort_buffer_t handle) {
    c.identities.erase(buffer(c,handle).identity);
    c.buffers.erase(handle);
}
bool conflicts(const Effects &earlier,const Effects &later) {
    return overlaps(earlier.writes,later.reads) || overlaps(earlier.writes,later.writes) ||
           overlaps(earlier.reads,later.writes);
}
bool conflicts(const QueuedTask &earlier,const QueuedTask &later) {
    if (!(earlier.buffers&later.buffers)) return false;
    for (const auto &a : earlier.bindings) for (const auto &b : later.bindings)
        if (a.buffer==b.buffer && conflicts(*a.effects,*b.effects)) return true;
    return false;
}
void flush_commands(Context &c,const std::vector<bool> *selected,bool conflict) {
    if (c.commands.empty()) return;
    LaunchBatch tasks;
    tasks.reserve(c.commands.size());
    for (size_t i=0; i<c.commands.size(); ++i)
        if (!selected || (*selected)[i]) tasks.push_back(c.commands[i].get());
    if (tasks.empty()) return;
    execute_batch(c,tasks);
    // No numerical work is replayable once submit has succeeded. Remove it
    // before any later source operation can ask for the state after the queue.
    for (const auto *task : tasks) unqueue(*task);
    if (!selected) c.commands.clear();
    else {
        size_t index=0;
        c.commands.erase(std::remove_if(c.commands.begin(),c.commands.end(),[&](const auto &) {
            return (*selected)[index++];
        }),c.commands.end());
    }
    ++c.stats.queue_submissions;
    if (conflict) ++c.stats.conflict_flushes;
    else ++c.stats.explicit_flushes;
    c.stats.pending_tasks=c.commands.size();
    c.queued_work=0;
    for (const auto &command : c.commands) {
        const auto work=launch_work(command->kernel);
        c.queued_work=add_work(c.queued_work,work);
    }
    trace(c,"queue_flush",nullptr,tasks.size());
}
// Submit the selected queued commands and their dependency ancestors, in their original relative order.
// Unrelated earlier tasks remain queued across this host boundary.
void flush_with_ancestors(Context &c,std::vector<bool> &selected) {
    for (size_t j=c.commands.size(); j-->0;) if (selected[j])
        for (size_t i=0; i<j; ++i) if (!selected[i] && conflicts(*c.commands[i],*c.commands[j])) selected[i]=true;
    flush_commands(c,&selected,true);
}
void drain_effects(Context &c,const std::vector<BoundEffects> &accesses) {
    if (c.commands.empty()) return;
    std::vector<bool> selected(c.commands.size(),false);
    uint64_t wanted=0;
    for (const auto &access : accesses) wanted|=buffer_bit(access.buffer);
    for (size_t i=0; i<c.commands.size(); ++i) if (c.commands[i]->buffers&wanted)
        for (const auto &queued : c.commands[i]->bindings) for (const auto &access : accesses)
            if (queued.buffer==access.buffer && conflicts(*queued.effects,access.effects)) selected[i]=true;
    flush_with_ancestors(c,selected);
}
void drain_accesses(Context &c,const fort_scope_plan_binding *bindings,size_t count) {
    if (c.commands.empty()) return;
    require(!count || bindings,FORT_SCOPE_ARGUMENT,"missing queue boundary accesses");
    std::vector<BoundEffects> accesses;
    accesses.reserve(count);
    for (size_t i=0; i<count; ++i)
        accesses.push_back({bindings[i].buffer,*parsed_effects(c,buffer(c,bindings[i].buffer),&bindings[i].access)});
    drain_effects(c,accesses);
}
void drain_resources(Context &c,const fort_buffer_t *handles,size_t count) {
    if (c.commands.empty()) return;
    require(!count || handles,FORT_SCOPE_ARGUMENT,"missing queue boundary resources");
    std::vector<bool> selected(c.commands.size(),false);
    uint64_t wanted=0;
    for (size_t i=0; i<count; ++i) {
        (void)buffer(c,handles[i]);
        wanted|=buffer_bit(handles[i]);
    }
    for (size_t i=0; i<c.commands.size(); ++i) if (c.commands[i]->buffers&wanted)
        for (const auto &queued : c.commands[i]->bindings)
            for (size_t k=0; k<count; ++k) if (queued.buffer==handles[k]) selected[i]=true;
    flush_with_ancestors(c,selected);
}
// What the members of a launch come to for each buffer. Each member is a part of the kernel with its own
// effects; the launch is accepted only when no member depends on another, judged on the actual sections, and
// then carries the union of their effects. One member is the ordinary single task.
const LaunchPlan &launch_plan(Context &c,const fort_scope_graph_member_v1 *members,size_t member_count) {
    auto &key=c.launch_plan_key;
    key.clear();
    key.push_back(member_count);
    bool readable=true;
    for (size_t m=0; m<member_count && readable; ++m) {
        key.push_back(members[m].binding_count);
        for (size_t i=0; i<members[m].binding_count && readable; ++i) {
            const auto &binding=members[m].bindings[i];
            // A buffer keeps its handle and its shape for as long as it is registered.
            key.push_back(binding.buffer);
            readable=access_words(key,buffer(c,binding.buffer).extents.size(),&binding.access);
        }
    }
    const uint64_t hash=hash_words(key);
    if (readable) {
        const auto found=c.launch_plans.find(hash);
        if (found!=c.launch_plans.end())
            for (const auto &known : found->second) if (known.key==key) return known;
    }
    LaunchPlan plan;
    for (size_t m=0; m<member_count; ++m) for (size_t i=0; i<members[m].binding_count; ++i) {
        const auto &binding=members[m].bindings[i]; auto &b=buffer(c,binding.buffer);
        for (size_t k=0; k<i; ++k)
            require(members[m].bindings[k].buffer!=binding.buffer,FORT_SCOPE_ALIAS,"queued task repeats a canonical buffer");
        auto parsed=parsed_effects(c,b,&binding.access);
        plan.buffers|=buffer_bit(binding.buffer);
        const auto shared=std::find_if(plan.bindings.begin(),plan.bindings.end(),[&](const QueuedBinding &earlier) {
            return earlier.buffer==binding.buffer;
        });
        if (shared==plan.bindings.end()) { plan.bindings.push_back({binding.buffer,std::move(parsed),&b}); continue; }
        // The same buffer under two members, including one array passed for
        // two arguments. The caller runs such members one after another.
        if (conflicts(*shared->effects,*parsed))
            throw Error(FORT_SCOPE_BOUNDARY,"members of a queued launch depend on each other");
        Budget budget;
        shared->effects=std::make_shared<const Effects>(Effects{
            unite(shared->effects->reads,parsed->reads,budget),
            unite(shared->effects->writes,parsed->writes,budget),
            unite(shared->effects->overwrites,parsed->overwrites,budget)});
    }
    require(readable,FORT_SCOPE_ARGUMENT,"invalid queued task effects");
    // Plans of buffers that are gone are never asked for again: handles are not given twice.
    if (c.launch_plan_count>=4096) { c.launch_plans.clear(); c.launch_plan_count=0; }
    // parsed_effects used the key of its own; this one is still whole.
    plan.key=key;
    auto &bucket=c.launch_plans[hash];
    bucket.push_back(std::move(plan));
    ++c.launch_plan_count;
    return bucket.back();
}
void enqueue_kernel(Context &c,uint64_t key,const fort_scope_kernel_v1 &kernel,const size_t *sizes,
                   const fort_scope_graph_member_v1 *members,size_t member_count) {
    require(key && members && member_count,FORT_SCOPE_ARGUMENT,"missing queued task or code key");
    require(kernel.version==FORT_SCOPE_GRAPH_ABI_VERSION && !kernel.reserved && kernel.function,
            FORT_SCOPE_ARGUMENT,"invalid kernel descriptor version or function");
    for (size_t axis=0; axis<3; ++axis)
        require(kernel.grid[axis] && kernel.block[axis],FORT_SCOPE_ARGUMENT,"kernel dimensions must be positive");
    require(kernel.shared_bytes<=std::numeric_limits<unsigned int>::max(),FORT_SCOPE_ARGUMENT,"kernel shared-memory size overflow");
    for (size_t m=0; m<member_count; ++m)
        require(!members[m].binding_count || members[m].bindings,FORT_SCOPE_ARGUMENT,"missing queued task effects");
    auto owned=std::make_unique<QueuedTask>();
    owned->kernel=kernel;
    const auto bytes=owned->capture_arguments(sizes);
    if (trace_enabled() && !injected("FORT_SCOPE_TEST_FAIL_TRACE_ALLOC"))
        owned->provenance.reset(new(std::nothrow) fort_scope_trace_state_v1(c.provenance));
    const auto &plan=launch_plan(c,members,member_count);
    for (const auto &binding : plan.bindings) {
        const auto &b=*binding.resource;
        require(!b.prepared,FORT_SCOPE_STATE,"queued resource already prepared");
        require(!b.bytes || b.device,FORT_SCOPE_STATE,"reserve queued device storage before enqueue");
    }
    owned->bindings=plan.bindings; owned->buffers=plan.buffers;
    Backend::before_enqueue(c);
    apply_queued(c,*owned);
    try { c.commands.push_back(std::move(owned)); }
    catch (...) { unqueue(*owned); throw; }
    for (const auto &binding : plan.bindings)
        if (!binding.effects->writes.empty()) note_write(c,*binding.resource);
    c.stats.pending_tasks=c.commands.size();
    const auto accepted_size=c.commands.size();
    const auto work=launch_work(kernel), held=c.queued_work;
    c.queued_work=add_work(c.queued_work,work);
    if (!c.queue_enabled || (c.queue_work_limit && c.queued_work>=c.queue_work_limit)) {
        // A launch that could not be submitted for want of a resource is not accepted either.
        const auto withdraw=[&]() {
            unqueue(*c.commands.back()); c.commands.pop_back(); c.stats.pending_tasks=c.commands.size();
            c.queued_work=held;
        };
        try { flush_commands(c); }
        catch (const Error &error) {
            if (error.status==FORT_SCOPE_RESOURCE || error.status==FORT_SCOPE_BOUNDARY) withdraw();
            throw;
        }
        catch (const Fragmented &) { withdraw(); throw; }
        catch (const std::bad_alloc &) { withdraw(); throw; }
    }
    ++c.stats.accepted_tasks; c.stats.copied_argument_bytes+=bytes;
    c.stats.peak_pending_tasks=std::max<uint64_t>(c.stats.peak_pending_tasks,accepted_size);
    trace(c,"queue_enqueue",nullptr,bytes);
}
void end(Context &c, Buffer &b, Side side) {
    require(b.prepared && b.prepared->side == side, FORT_SCOPE_STATE, "missing or mismatched access begin");
    b.state = std::move(b.prepared->after);
    changed(b);
    b.prepared.reset();
    trace(c, side==Side::Device ? "device_commit" : "host_commit", &b);
}
void queue_publication(Context &c, Buffer &b) {
    require(!b.prepared, FORT_SCOPE_STATE, "unfinished buffer access at scope boundary");
    ensure_physical(c,b,physical_values(b.state));
}
void publish(Context &c, Buffer &b) {
    queue_publication(c, b);
    wait(c);
}
void release(Context &c, Buffer &b) {
    if (!b.device) return;
    Backend::release_device(c,b);
    b.device = nullptr;
    c.stats.allocated_bytes -= b.bytes;
    trace(c, "release", &b, b.bytes);
}
void reserve_devices(Context &c,const fort_buffer_t *handles,size_t count,void **devices) {
    require(!count || handles,FORT_SCOPE_ARGUMENT,"missing task reservation handles");
    if (!count) return;
    const auto budget=field_budget(c);
    std::vector<Buffer *> requested;
    requested.reserve(count);
    // The buffers of this request carry its number.
    uint64_t request=++c.reservations;
    size_t footprint=0,missing=0,reused=0;
    for (size_t i=0;i<count;++i) {
        auto &b=buffer(c,handles[i]);
        require(!b.prepared,FORT_SCOPE_STATE,"storage reservation during a prepared resource access");
        if (b.reservation==request) continue;
        b.reservation=request;
        require(b.bytes<=budget-footprint,FORT_SCOPE_RESOURCE,"task device footprint exceeds the declared scope budget");
        footprint+=b.bytes;
        if (b.device) ++reused;
        else missing+=b.bytes; // bounded by the checked unique footprint
        requested.push_back(&b);
    }
    require(c.stats.allocated_bytes<=budget,FORT_SCOPE_STATE,"resident allocations exceed the declared scope budget");
    auto available=budget-static_cast<size_t>(c.stats.allocated_bytes);
    if (missing>available && !c.commands.empty()) {
        // Kernel arguments in accepted commands contain allocation pointers.
        // Submit that queue before any possible victim can be retired.
        flush_commands(c);
        ++c.stats.pressure_flushes;
        available=budget-static_cast<size_t>(c.stats.allocated_bytes);
        // The submission reserved buffers of its own.
        request=++c.reservations;
        for (auto *b : requested) b->reservation=request;
    }
    std::vector<Buffer *> victims;
    if (missing>available) {
        struct Candidate { Buffer *buffer; bool dirty; };
        std::vector<Candidate> candidates;
        candidates.reserve(c.buffers.size());
        for (auto &entry : c.buffers) {
            auto &b=*entry.second;
            if (b.device && !b.prepared && b.reservation!=request) {
                // A readonly replica can be dropped without publication.
                // Include physically current bytes even when their logical
                // definition was killed: retirement must preserve storage,
                // and a partial host probe does not make a dirty buffer clean.
                bool dirty = true;
                try {
                    Budget region_budget;
                    dirty = !difference(b.state.device_current,b.state.host_current,region_budget).empty();
                } catch (const Fragmented &) {
                    dirty = true;
                }
                candidates.push_back({&b,dirty});
            }
        }
        std::sort(candidates.begin(),candidates.end(),[](const Candidate &a,const Candidate &b) {
            if(a.dirty!=b.dirty)return !a.dirty;
            return a.buffer->last_device_use!=b.buffer->last_device_use ?
                a.buffer->last_device_use<b.buffer->last_device_use : a.buffer->handle<b.buffer->handle;
        });
        auto remaining=missing-available;
        for (const auto &candidate : candidates) {
            auto *b=candidate.buffer;
            victims.push_back(b);
            if (b->bytes>=remaining) { remaining=0; break; }
            remaining-=b->bytes;
        }
        require(!remaining,FORT_SCOPE_RESOURCE,"prepared resources pin the remaining device budget");
    }
    const auto downloads=c.stats.download_bytes;
    settle_downloads_on_failure(c, [&]() {
        for (auto *b : victims) {
            const auto before=c.stats.download_bytes;
            queue_publication(c,*b);
            const auto bytes=c.stats.download_bytes-before;
            if (bytes) { ++c.stats.dirty_evictions; c.stats.dirty_download_bytes+=bytes; }
        }
    });
    // Publications borrow caller host memory. Complete the whole batch before
    // returning a host mirror as current or retiring its source allocation.
    if (c.stats.download_bytes!=downloads) wait(c);
    if (!victims.empty()) budget_warning(c,"the least recently used ones now move back to the host");
    for (auto *b : victims) {
        release(c,*b);
        b->state.device_current.clear();
        changed(*b);
        ++c.stats.evictions; c.stats.evicted_bytes+=b->bytes;
        trace(c,"evict",b,b->bytes);
    }
    for (auto *b : requested) allocate(c,*b);
    for (auto *b : requested) touch_device(c,*b);
    ++c.stats.reserve_batches;
    c.stats.requested_resources+=requested.size(); c.stats.reuse_hits+=reused;
    if (devices) for (size_t i=0;i<count;++i) devices[i]=buffer(c,handles[i]).device;
}
template<class F> int guarded(F &&f) noexcept {
    try { f(); return FORT_SCOPE_OK; }
    catch (const Error &error) { diagnostic(error.what()); return error.status; }
    catch (const Fragmented &) { diagnostic("section fragmentation requires a scope boundary"); return FORT_SCOPE_BOUNDARY; }
    catch (const std::bad_alloc &) { diagnostic("scope metadata allocation failed"); return FORT_SCOPE_RESOURCE; }
    catch (const std::exception &error) { diagnostic(error.what()); return FORT_SCOPE_STATE; }
    catch (...) { diagnostic("unknown scope runtime failure"); return FORT_SCOPE_STATE; }
}
template<class F> int protect(F &&f) noexcept {
    fort_runtime::HostFloatingEnvironment floating_environment;
    if (!floating_environment.valid()) {
        diagnostic("cannot preserve the caller floating-point environment");
        return FORT_SCOPE_RESOURCE;
    }
    return guarded(std::forward<F>(f));
}
template<bool keep_environment, bool admit_failed, class F>
int enter(fort_scope_t handle, F &&f) noexcept {
    auto run = [&]() {
        const auto c = lookup(handle);
        std::lock_guard<std::mutex> lock(c->mutex);
        require(!c->closed, FORT_SCOPE_STALE, "invalid or stale scope handle");
        if constexpr (!admit_failed)
            require(!c->poisoned, FORT_SCOPE_EXECUTION, "scope has an execution failure; unsafe replay prohibited");
        f(*c);
    };
    if constexpr (keep_environment) return protect(run);
    else return guarded(run);
}
template<class F> int with(fort_scope_t handle, F &&f) noexcept {
    return enter<true,false>(handle,std::forward<F>(f));
}
template<class F> int with_failed(fort_scope_t handle, F &&f) noexcept {
    return enter<true,true>(handle,std::forward<F>(f));
}
// Metadata queries do no floating-point work. Each Entry asks several per array.
template<class F> int inquire(fort_scope_t handle, F &&f) noexcept {
    return enter<false,false>(handle,std::forward<F>(f));
}
}
extern "C" void fort_scope_trace_set_v1(fort_scope_t h, uint32_t mask, const char *routine,
                                          const char *implementation, fort_scope_trace_state_v1 *previous) {
    if (previous) previous->version = 0;
    if (!trace_enabled()) return;
    if (mask & ~uint32_t(FORT_SCOPE_TRACE_ALL)) return;
    try {
        const auto c = lookup(h);
        std::lock_guard<std::mutex> lock(c->mutex);
        if (c->closed) return;
        if (previous) { *previous = c->provenance; previous->version = FORT_SCOPE_TRACE_ABI_VERSION; }
        auto &p = c->provenance;
        p.version = FORT_SCOPE_TRACE_ABI_VERSION;
        if (mask & FORT_SCOPE_TRACE_ROUTINE) trace_id(p.routine, routine);
        if (mask & FORT_SCOPE_TRACE_IMPLEMENTATION) trace_id(p.implementation, implementation);
        if (mask) trace(*c, "position");
    } catch (...) {} // Even a stale/foreign diagnostic handle cannot fail work.
}
extern "C" void fort_scope_trace_restore_v1(fort_scope_t h, const fort_scope_trace_state_v1 *previous) {
    if (!trace_enabled()) return;
    if (!previous || previous->version != FORT_SCOPE_TRACE_ABI_VERSION || previous->reserved) return;
    try {
        const auto c = lookup(h);
        std::lock_guard<std::mutex> lock(c->mutex);
        if (c->closed) return;
        auto &p = c->provenance;
        p = {};
        p.version = FORT_SCOPE_TRACE_ABI_VERSION;
        trace_id(p.routine, previous->routine); trace_id(p.implementation, previous->implementation);
        trace(*c, "restore");
    } catch (...) {}
}
extern "C" uint32_t fort_scope_abi_version() { return FORT_SCOPE_ABI_VERSION; }
extern "C" const char *fort_scope_error() { return last_error; }
extern "C" int fort_scope_create(int device, fort_scope_t *out) {
    return protect([&]() {
        require(out && device >= 0, FORT_SCOPE_ARGUMENT, "invalid context output or device");
        auto c = std::make_shared<Context>(device);
        auto handle = token();
        c->handle = handle;
        {
            std::lock_guard<std::mutex> lock(registry_mutex);
            contexts.emplace(handle, c);
        }
        *out = handle;
        trace(*c, "create");
    });
}
extern "C" int fort_scope_domain_device_get_v1(fort_scope_domain_t h,int *out) {
    return with_failed(h,[&](Context &c) {
        require(out,FORT_SCOPE_ARGUMENT,"missing residency device output");
        *out=c.device;
    });
}
namespace {
void check_workspace_capacity(const Context &c,size_t bytes) {
    require(bytes<=c.device_budget && c.stats.allocated_bytes<=c.device_budget-bytes,
            FORT_SCOPE_RESOURCE,"external workspace exceeds residency budget");
}
}
extern "C" int fort_scope_domain_workspace_reserve_v1(fort_scope_domain_t h,size_t bytes,uint64_t *out) {
    return with(h,[&](Context &c) {
        require(out,FORT_SCOPE_ARGUMENT,"missing external workspace lease output");
        require(bytes<=std::numeric_limits<size_t>::max()-c.workspace_bytes,FORT_SCOPE_RESOURCE,"workspace byte overflow");
        check_workspace_capacity(c,c.workspace_bytes+bytes);
        const auto lease=token();
        c.workspaces.emplace(lease,bytes);
        c.workspace_bytes+=bytes;
        *out=lease;
    });
}
extern "C" int fort_scope_domain_workspace_resize_v1(fort_scope_domain_t h,uint64_t lease,size_t bytes) {
    return with(h,[&](Context &c) {
        auto found=c.workspaces.find(lease);
        require(found!=c.workspaces.end(),FORT_SCOPE_STALE,"foreign or stale external workspace lease");
        const auto other=c.workspace_bytes-found->second;
        require(bytes<=std::numeric_limits<size_t>::max()-other,FORT_SCOPE_RESOURCE,"workspace byte overflow");
        check_workspace_capacity(c,other+bytes);
        c.workspace_bytes=other+bytes; found->second=bytes;
    });
}
extern "C" int fort_scope_domain_workspace_release_v1(fort_scope_domain_t h,uint64_t lease) {
    return with_failed(h,[&](Context &c) {
        auto found=c.workspaces.find(lease);
        require(found!=c.workspaces.end(),FORT_SCOPE_STALE,"foreign or stale external workspace lease");
        c.workspace_bytes-=found->second; c.workspaces.erase(found);
    });
}
extern "C" int fort_scope_set_device_budget(fort_scope_t h, size_t bytes) {
    return with(h, [&](Context &c) {
        require(!c.ready && bytes>=c.workspace_bytes,FORT_SCOPE_STATE,
                "device budget must precede initialization and cover external workspaces");
        c.device_budget = bytes;
    });
}
extern "C" int fort_scope_device_budget_default_v1(int device, size_t *out) {
    return protect([&]() {
        require(out && device>=0,FORT_SCOPE_ARGUMENT,"invalid device or missing budget output");
        const char *stated=std::getenv("FORT_RESIDENT_DEVICE_BUDGET");
        if(stated) {
            // A count of bytes, or a count followed by K, M or G (powers of 1024).
            char *end=nullptr;
            const auto count=read_digits(stated,end);
            unsigned shift=0;
            if(end && (*end=='K' || *end=='k')) { shift=10; ++end; }
            else if(end && (*end=='M' || *end=='m')) { shift=20; ++end; }
            else if(end && (*end=='G' || *end=='g')) { shift=30; ++end; }
            require(count && !*end && *count && *count<=(std::numeric_limits<size_t>::max()>>shift),FORT_SCOPE_ARGUMENT,
                    "FORT_RESIDENT_DEVICE_BUDGET must be a positive count of bytes, optionally with K, M or G");
            *out=size_t(*count)<<shift;
            return;
        }
        *out=Backend::budget(device);
    });
}
extern "C" int fort_scope_domain_budget_get_v1(fort_scope_domain_t h,size_t *budget,size_t *unclaimed) {
    return with_failed(h,[&](Context &c) {
        require(budget && unclaimed,FORT_SCOPE_ARGUMENT,"missing residency budget output");
        *budget=c.device_budget;
        const size_t claimed=c.workspace_bytes+c.stats.allocated_bytes;
        *unclaimed=claimed<c.device_budget ? c.device_budget-claimed : 0;
    });
}
static int register_buffer(fort_scope_t h, uint64_t identity, uint64_t generation,
                           const fort_scope_layout *layout, bool full_initialized, fort_buffer_t *out) {
    return with(h, [&](Context &c) {
        require(layout && out && identity && generation && layout->rank && layout->rank <= rank_limit &&
                layout->extents && layout->lower_bounds &&
                layout->element_bytes && layout->type <= FORT_SCOPE_LOGICAL, FORT_SCOPE_ARGUMENT, "invalid buffer registration");
        const size_t widths[] = {layout->element_bytes, 4, 8, 4, 1};
        require(widths[layout->type] == layout->element_bytes, FORT_SCOPE_ARGUMENT, "element width does not match type");
        auto b = std::make_unique<Buffer>();
        b->identity = identity; b->generation = generation; b->host = layout->host;
        b->type = layout->type; b->element_bytes = layout->element_bytes;
        b->extents.assign(layout->extents, layout->extents+layout->rank);
        b->lower.assign(layout->lower_bounds, layout->lower_bounds+layout->rank);
        // Empty arrays never read storage, including overflowing other extents.
        bool is_empty = std::find(b->extents.begin(), b->extents.end(), 0) != b->extents.end();
        size_t stride = is_empty ? 0 : b->element_bytes;
        for (size_t extent : b->extents) { b->strides.push_back(stride); stride = multiply(stride, extent); }
        b->bytes = stride;
        require(!b->bytes || b->host, FORT_SCOPE_ARGUMENT, "nonempty buffer has no host storage");
        // Validate before the identity lookup too: a duplicate is not an excuse
        // to accept malformed coordinates. Existing freshness remains intact.
        const auto initial = sections(*b, nullptr, 0, full_initialized);
        const auto existing = c.identities.find(identity);
        if (existing != c.identities.end()) {
            auto &old = buffer(c, existing->second);
            require(old.generation == generation, FORT_SCOPE_STALE, "allocation generation changed; unregister before changing storage");
            require(old.host == b->host && old.extents == b->extents && old.lower == b->lower && old.type == b->type &&
                    old.element_bytes == b->element_bytes, FORT_SCOPE_ARGUMENT, "inconsistent registration of a logical buffer");
            *out = old.handle; return;
        }
        const auto first = reinterpret_cast<uintptr_t>(b->host);
        require(b->bytes <= std::numeric_limits<uintptr_t>::max()-first, FORT_SCOPE_ARGUMENT, "host address range overflow");
        for (const auto &entry : c.buffers) {
            const auto &old = *entry.second;
            const auto other = reinterpret_cast<uintptr_t>(old.host);
            require(!b->bytes || !old.bytes || first+b->bytes <= other || other+old.bytes <= first,
                    FORT_SCOPE_ALIAS, "overlapping registrations require one canonical buffer");
        }
        b->state.initialized = b->state.host_current = initial;
        changed(*b);
        note_write(c,*b);
        b->handle = token();
        const auto handle = b->handle;
        c.buffers.emplace(handle, std::move(b));
        try { c.identities.emplace(identity, handle); }
        catch (...) { c.buffers.erase(handle); throw; }
        *out = handle;
    });
}
extern "C" int fort_scope_register(fort_scope_t h, uint64_t identity, uint64_t generation,
                                   const fort_scope_layout *layout, int initialized, fort_buffer_t *out) {
    if (initialized != 0 && initialized != 1)
        return fort_scope_report_error(FORT_SCOPE_ARGUMENT, "host initialization flag must be zero or one");
    return register_buffer(h, identity, generation, layout, initialized != 0, out);
}
extern "C" int fort_scope_forget_definition(fort_scope_t h, fort_buffer_t handle) {
    return with(h, [&](Context &c) {
        drain_resources(c,&handle,1);
        auto &b = buffer(c, handle);
        require(!b.prepared, FORT_SCOPE_STATE, "definition change during a prepared buffer access");
        b.state.initialized.clear(); changed(b); note_write(c,b);
        trace(c, "forget_definition", &b);
    });
}
extern "C" int fort_scope_layout_get(fort_scope_t h, fort_buffer_t b, fort_scope_layout *out) {
    return inquire(h, [&](Context &c) {
        require(out, FORT_SCOPE_ARGUMENT, "missing layout output");
        auto &a = buffer(c,b);
        *out = {static_cast<uint32_t>(a.extents.size()), a.type, a.element_bytes, a.host, a.extents.data(), a.lower.data(), a.generation};
    });
}
extern "C" int fort_scope_host_end(fort_scope_t h, fort_buffer_t b) {
    return with(h, [&](Context &c) { end(c, buffer(c,b), Side::Host); });
}
extern "C" int fort_scope_access_begin_v1(fort_scope_t h, const fort_scope_plan_binding *bindings,
                                           size_t count, int device, void **devices) {
    return with(h, [&](Context &c) {
        require(device == 0 || device == 1, FORT_SCOPE_ARGUMENT, "invalid task access execution mode");
        try { begin_accesses(c, bindings, count, device != 0, devices); }
        catch (const Error &error) {
            if (device && error.status==FORT_SCOPE_RESOURCE)
                budget_warning(c,"loop nests whose arrays do not fit together run on the host");
            throw;
        }
    });
}
extern "C" int fort_scope_original_host_begin_v1(fort_scope_t h, const fort_scope_plan_binding *bindings,
                                                  size_t count) {
    return with(h, [&](Context &c) {
        begin_accesses(c, bindings, count, false, nullptr, AccessContract::OriginalHost);
    });
}
extern "C" int fort_scope_external_execute_v1(fort_scope_t h,const fort_scope_external_call_v1 *call,
                                               fort_scope_external_worker_v1 worker,void *user,
                                               fort_scope_external_report_v1 *out) {
    if(out) { *out={}; out->version=FORT_SCOPE_EXTERNAL_ABI_VERSION; }
    const int status=with(h,[&](Context &c) {
        require(call && out && call->version==FORT_SCOPE_EXTERNAL_ABI_VERSION && !call->reserved &&
                (!call->binding_count || (call->bindings && worker)),
                FORT_SCOPE_ARGUMENT,"invalid external transaction");
        if(!call->binding_count) return;
        if(call->workspace_lease) {
            const auto found=c.workspaces.find(call->workspace_lease);
            require(found!=c.workspaces.end(),FORT_SCOPE_STALE,"foreign or stale external workspace lease");
            require(call->workspace_bytes<=found->second,FORT_SCOPE_RESOURCE,"external workspace claim is too small");
        } else require(!call->workspace_bytes,FORT_SCOPE_ARGUMENT,"external workspace requires a residency lease");
        std::vector<fort_scope_plan_binding> bindings;
        std::vector<fort_scope_external_view_v1> views;
        std::vector<void *> devices(call->binding_count);
        std::unordered_set<fort_buffer_t> seen;
        bindings.reserve(call->binding_count); views.reserve(call->binding_count);
        for(size_t i=0;i<call->binding_count;++i) {
            const auto &binding=call->bindings[i]; auto &b=buffer(c,binding.buffer);
            require(seen.insert(binding.buffer).second,FORT_SCOPE_ALIAS,"external transaction repeats a canonical resource");
            require(binding.type==b.type && binding.rank==b.extents.size() && binding.element_bytes==b.element_bytes,
                    FORT_SCOPE_ARGUMENT,"external transaction type or rank mismatch");
            require(!b.prepared,FORT_SCOPE_STATE,"external transaction overlaps a prepared access");
            bindings.push_back({binding.buffer,binding.access});
            views.push_back({b.handle,b.generation,b.type,static_cast<uint32_t>(b.extents.size()),b.element_bytes,b.bytes,
                             b.extents.data(),b.strides.data(),b.lower.data(),nullptr});
        }
        bool submission_uncertain=false;
        try {
            begin_accesses(c,bindings.data(),bindings.size(),true,devices.data());
            initialize(c);
            for(size_t i=0;i<views.size();++i) views[i].device=devices[i];
            int started=-1, result=FORT_SCOPE_EXECUTION;
            try {
                Backend::DeviceGuard guard(c);
                void *stream=Backend::stream(c);
                result=worker(user,views.data(),views.size(),stream,&started);
            } catch(...) {
                submission_uncertain=true;
                out->started=1; c.poisoned=true;
                throw Error(FORT_SCOPE_EXECUTION,"external callback exception; unsafe replay prohibited");
            }
            submission_uncertain=started!=0;
            out->started=started==0 ? 0u : 1u;
            require(!c.poisoned,FORT_SCOPE_EXECUTION,"external device restoration failed");
            if((started!=0 && started!=1) || (result==FORT_SCOPE_OK && started!=1) ||
                    (result!=FORT_SCOPE_OK && (started || result==FORT_SCOPE_EXECUTION ||
                                              result<FORT_SCOPE_ARGUMENT || result>FORT_SCOPE_STATE))) {
                c.poisoned=true;
                throw Error(FORT_SCOPE_EXECUTION,"external execution failed or submission state missing; unsafe replay prohibited");
            }
            if(result!=FORT_SCOPE_OK) throw Error(result,"external callback rejected before submission");
            if(injected("FORT_SCOPE_TEST_FAIL_EXTERNAL_COMMIT")) throw std::bad_alloc();
            mark_context_pending(c);
            for(const auto &binding : bindings) end(c,buffer(c,binding.buffer),Side::Device);
            out->committed=1;
            trace(c,"external_commit",nullptr,bindings.size());
        } catch(...) {
            if(submission_uncertain) c.poisoned=true;
            for(const auto &binding : bindings) {
                const auto found=c.buffers.find(binding.buffer);
                if(found!=c.buffers.end()) found->second->prepared.reset();
            }
            if(submission_uncertain) {
                out->started=1;
                throw Error(FORT_SCOPE_EXECUTION,"external submission or commit failed; unsafe replay prohibited");
            }
            throw;
        }
    });
    if(out) out->status=status;
    return status;
}
static void observe_resources(Context &c, const fort_buffer_t *handles, size_t count) {
    require(!count || handles, FORT_SCOPE_ARGUMENT, "missing observed buffers");
    drain_resources(c,handles,count);
    std::vector<Region> physical(count);
    std::vector<std::vector<fort_scope_section>> regions(count);
    std::vector<fort_scope_plan_binding> bindings(count);
    for (size_t i=0; i<count; ++i) {
        auto &b = buffer(c, handles[i]);
        // Original entry expressions may observe newer physical bytes whose
        // logical definition is unknown or was killed. Publication must not
        // lose those versions, and does not turn them into value-read proofs.
        physical[i] = physical_values(b.state);
        for (const auto &part : physical[i])
            regions[i].push_back({part.lo.data(),part.hi.data()});
        bindings[i] = {handles[i],{0,regions[i].size(),regions[i].data(),0,nullptr,0,nullptr}};
    }
    begin_accesses(c,bindings.data(),count,false,nullptr,AccessContract::OriginalHost);
    for (size_t i=0; i<count; ++i) end(c,buffer(c,handles[i]),Side::Host);
    trace(c,"observe",nullptr,count);
}
extern "C" int fort_scope_observe_v1(fort_scope_t h, const fort_buffer_t *handles, size_t count) {
    return with(h, [&](Context &c) { observe_resources(c,handles,count); });
}
extern "C" int fort_scope_write_version_v1(fort_scope_t h, const fort_buffer_t *handles, size_t count,
                                           uint64_t *version) {
    return inquire(h, [&](Context &c) {
        require(handles && count && version, FORT_SCOPE_ARGUMENT, "missing buffers or write version output");
        uint64_t latest = 0;
        for (size_t i=0; i<count; ++i) latest = std::max(latest, buffer(c,handles[i]).written);
        *version = latest;
    });
}
extern "C" int fort_scope_discard_v1(fort_scope_t h, fort_buffer_t handle) {
    return with(h, [&](Context &c) {
        drain_resources(c,&handle,1);
        auto &b = buffer(c,handle);
        require(!b.prepared, FORT_SCOPE_STATE, "discard during a prepared buffer access");
        // Storage remains live and future kernels share the stream. Forgetting
        // dead values needs neither publication nor completion of old writes.
        forget_values(c,b);
        trace(c,"discard",&b);
    });
}
// The owner is about to define the buffer again and its values are dead.
// Forgetting them has to follow every queued user, which would submit the
// queue at each reuse. A buffer that queued work still touches keeps its
// values instead: the new definition replaces them in queue order. So does
// a buffer that is whole on the device and nowhere else: its state is the
// one the new definition leaves, and work that changes no state costs the
// queue nothing. The only thing given up is the check that nothing reads
// the dead values first.
extern "C" int fort_scope_recycle_v1(fort_scope_t h, fort_buffer_t handle) {
    return with(h, [&](Context &c) {
        auto &b = buffer(c,handle);
        require(!b.prepared, FORT_SCOPE_STATE, "recycle during a prepared buffer access");
        if (b.queued) { trace(c,"recycle_queued",&b); return; }
        if (b.device_whole && b.state.host_current.empty()) { trace(c,"recycle_kept",&b); return; }
        forget_values(c,b);
        trace(c,"discard",&b);
    });
}
extern "C" int fort_scope_retire_v1(fort_scope_t h, fort_buffer_t handle) {
    return with(h, [&](Context &c) {
        drain_resources(c,&handle,1);
        auto &b = buffer(c,handle);
        require(!b.prepared, FORT_SCOPE_STATE, "retirement during a prepared buffer access");
        // No value is observable, but returning borrowed host storage while an
        // earlier upload still reads it would violate its lifetime contract.
        release(c,b);
        wait(c);
        trace(c,"retire",&b);
        forget_buffer(c,handle);
    });
}
extern "C" int fort_scope_device_end(fort_scope_t h, fort_buffer_t b) {
    return with(h, [&](Context &c) { end(c, buffer(c,b), Side::Device); if (c.ready) mark_context_pending(c); });
}
extern "C" int fort_scope_device_reserve_many_v1(fort_scope_t h,const fort_buffer_t *handles,size_t count,void **out) {
    return with(h, [&](Context &c) {
        require(!count || out,FORT_SCOPE_ARGUMENT,"missing reserved device pointer outputs");
        reserve_devices(c,handles,count,out);
    });
}
extern "C" int fort_scope_cancel_access(fort_scope_t h, fort_buffer_t b) {
    return with(h, [&](Context &c) { buffer(c,b).prepared.reset(); });
}
extern "C" int fort_scope_gpu_enter(fort_scope_t h, int *previous, void **stream) {
    return with(h, [&](Context &c) {
        require(previous && stream, FORT_SCOPE_ARGUMENT, "missing GPU entry outputs");
        initialize(c);
        Backend::enter(c,*previous);
        *stream=Backend::stream(c);
    });
}
extern "C" int fort_scope_gpu_leave(fort_scope_t h, int previous) {
    // Restoration is required even when a numerical error poisoned the scope.
    return with_failed(h, [&](Context &c) {
        Backend::leave(c,previous);
    });
}
extern "C" int fort_scope_note_launch(fort_scope_t h) {
    return with(h, [&](Context &c) {
        require(c.ready, FORT_SCOPE_STATE, "GPU launch recorded without entering the context device");
        ++c.stats.launches; mark_context_pending(c); trace(c, "launch");
    });
}
extern "C" int fort_scope_graph_enqueue_v1(fort_scope_t h,uint64_t key,
                                            const fort_scope_graph_task_v1 *task,const size_t *sizes) {
    return with(h,[&](Context &c) {
        require(task,FORT_SCOPE_ARGUMENT,"missing queued task or code key");
        const fort_scope_graph_member_v1 member{task->bindings,task->binding_count};
        enqueue_kernel(c,key,task->kernel,sizes,&member,1);
    });
}
extern "C" int fort_scope_graph_enqueue_members_v1(fort_scope_t h,uint64_t key,const fort_scope_kernel_v1 *kernel,
                                                    const size_t *sizes,const fort_scope_graph_member_v1 *members,
                                                    size_t member_count) {
    return with(h,[&](Context &c) {
        require(kernel,FORT_SCOPE_ARGUMENT,"missing queued task or code key");
        enqueue_kernel(c,key,*kernel,sizes,members,member_count);
    });
}
extern "C" int fort_scope_graph_flush_v1(fort_scope_t h) {
    return with(h,[&](Context &c) { flush_commands(c); });
}
extern "C" int fort_scope_graph_queue_cancel_v1(fort_scope_t h) {
    return with(h,[&](Context &c) {
        drop_queued_commands(c);
        trace(c,"queue_cancel");
    });
}
extern "C" int fort_scope_execution_error(fort_scope_t h, const char *message) {
    return with_failed(h, [&](Context &c) {
        const char *reason = c.poisoned && last_error[0] ? last_error : message;
        c.poisoned = true;
        throw Error(FORT_SCOPE_EXECUTION, reason ? reason : "scoped numerical execution failed");
    });
}
extern "C" int fort_scope_report_error(int status, const char *message) {
    if (status != FORT_SCOPE_OK) diagnostic(message ? message : "scoped entry error");
    return status;
}
extern "C" int fort_scope_wait(fort_scope_t h) {
    return with(h, [&](Context &c) { flush_commands(c); wait(c); });
}
extern "C" int fort_scope_stats_get_v2(fort_scope_t h, fort_scope_stats_v2 *out) {
    return with_failed(h, [&](Context &c) { require(out, FORT_SCOPE_ARGUMENT, "missing stats output"); *out = c.stats; });
}
namespace {
// Take the context out of the registry: its handle is stale from here on.
std::shared_ptr<Context> take_from_registry(fort_scope_t handle) {
    std::lock_guard<std::mutex> lock(registry_mutex);
    const auto found = contexts.find(handle);
    require(found != contexts.end(), FORT_SCOPE_STALE, "invalid or stale scope handle");
    auto c = std::move(found->second);
    contexts.erase(found);
    return c;
}
// Free what the context keeps, without publishing any value or running any queued work.
// Each kind of resource goes apart from the others: a failure to free one keeps none of the rest.
// Returns whether the device's use of the caller's host memory was seen to end.
bool dispose(Context &c) noexcept {
    // Work still queued was never submitted, and never runs.
    drop_queued_commands(c);
    const bool settled = Backend::dispose_device(c);
    c.completions.clear(); c.unfenced_upload_buffers.clear();
    // Unfinished accesses and workspace leases go with the context.
    c.buffers.clear(); c.identities.clear(); c.workspaces.clear(); c.workspace_bytes = 0;
    c.closed = true;
    trace(c, "dispose");
    statistics_trace(c);
    return settled;
}
}
extern "C" int fort_scope_dispose_v1(fort_scope_t h) {
    std::shared_ptr<Context> c;
    bool settled = false;
    const auto status = protect([&]() {
        c = take_from_registry(h);
        std::lock_guard<std::mutex> lock(c->mutex);
        require(!c->closed, FORT_SCOPE_STALE, "invalid or stale scope handle");
        settled = dispose(*c);
    });
    if (status != FORT_SCOPE_OK || settled) return status;
    return fort_scope_report_error(FORT_SCOPE_EXECUTION,
                                   "the device's use of borrowed host memory could not be seen to end");
}
#ifdef FORT_SCOPE_CPU_TEST
// For the tests of the reference backend: the bytes of all contexts' device copies.
extern "C" size_t fort_scope_test_reference_bytes() { return Backend::reference_bytes.load(); }
// For the tests of the reference backend: the hashes the context keeps parsed lists of sections under,
// and the lists its bound counts.
extern "C" int fort_scope_test_parsed_access_lists(fort_scope_t h, size_t *hashes, size_t *lists) {
    return with_failed(h, [&](Context &c) {
        require(hashes && lists, FORT_SCOPE_ARGUMENT, "missing output");
        *hashes = c.parsed_accesses.size(); *lists = c.parsed_access_count;
    });
}
#endif
extern "C" int fort_scope_unregister(fort_scope_t h, fort_buffer_t handle) {
    return with(h, [&](Context &c) {
        drain_resources(c,&handle,1);
        auto &b = buffer(c,handle); publish(c,b); release(c,b);
        forget_buffer(c,handle);
    });
}
extern "C" int fort_scope_close(fort_scope_t h) {
    const auto status = with(h, [&](Context &c) {
        for(const auto &entry:c.buffers) require(!entry.second->prepared,FORT_SCOPE_STATE,"unfinished buffer access at context close");
        require(c.workspaces.empty(),FORT_SCOPE_STATE,"context closed with outstanding workspace leases");
        flush_commands(c);
        const bool ordered_release = Backend::ordered_release(c);
        // Close has no intervening host consumer. Queue every publication and
        // retirement on the same stream before its one completion wait. Keep
        // immediate publication for the synchronous allocator/reference path.
        settle_downloads_on_failure(c, [&]() {
            for (auto &entry : c.buffers) {
                if (ordered_release) queue_publication(c, *entry.second);
                else publish(c, *entry.second);
            }
        });
        for (auto &entry : c.buffers) release(c, *entry.second);
        wait(c);
        Backend::close(c);
        c.buffers.clear(); c.identities.clear(); c.closed = true;
        trace(c, "close");
        statistics_trace(c);
    });
    if (status == FORT_SCOPE_OK) {
        std::lock_guard<std::mutex> lock(registry_mutex); contexts.erase(h);
    }
    return status;
}

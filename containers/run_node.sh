#!/usr/bin/env bash
# Submit the selected workflow used by local/container entrypoints.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace="${WORKSPACE_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
node="" partition="" account="" config="" steps=""
precision="" grid="" domain_size="" end_time="" cfl="" advection="" re_number="" timeout="" build_timeout=""
deps="${DEPS_ROOT:-}" solver="${SOLVER_ROOT:-}" cache="${CACHE_ROOT:-}"
output="${OUTPUT_DIR:-}" work="${WORK_DIR:-}"
elmm=master case_name=channel-simple threads=4 gpu_threads=1 gpu_budget="" jobs="" repeats=7 warmups=1 arch=auto
cpus=8 memory=32G time_limit="" gpus=1 runtime=auto
sif="${SIF_FILE:-${workspace}/fortran-abomination.sif}"
wait_job=1 dry_run=0 interactive=0 jobs_explicit=0 fast_fp=0 nsys=0
nsys_steps=""
extra=()

usage() {
    cat <<'EOF'
Usage: run_on_node.sh [OPTIONS] NODE [-- EXTRA_RESIDENT_ARGS...]
Submit a fresh resident comparison; no local fallback or headnode setup.

  --experiment resident           Optional; resident is the only experiment
  --deps DIR --solver DIR         Optional dependency and solver checkouts in place of the pinned revisions
  --cache DIR                     Or CACHE_ROOT: downloads kept between runs (default: WORKSPACE/.cache)
  --elmm master|dev               ELMM of its master branch (default) or the head of its development branch
  --case NAME                     channel-simple (default) or channel
  --config DIR                    Explicit application configuration
  --precision dp|sp               Floating-point precision (default: dp)
  --fast-fp                       Opt in to FMA contraction and fast CUDA div/sqrt, and to a native
                                  control compiled as ELMM's own release build
  --nsys                          Run an isolated Nsight Systems profile of the GPU binary
  --nsys-steps N                  Cap timesteps for the Nsight Systems profile (implies --nsys)
  --grid NXxNYxNZ                 Override grid cell counts (e.g. 64x32x32 or 64,32,32)
  --domain-size LXxLYxLZ          Override domain lengths (e.g. 12x4x2 or 12,4,2)
  --steps N                       Optional timestep cap (smoke experiment)
  --end-time T                    Override time_stepping.conf end_time
  --cfl VAL                       Override time_stepping.conf CFL
  --advection 2|4|5|6             Override main.conf advection method
  --re VAL                        Override main.conf Reynolds number Re
  --timeout SEC                   Per-process application timeout in seconds
  --build-timeout SEC             Build timeout in seconds
  --threads N|all --jobs N         Defaults: 4 threads both runs start with, build jobs = CPUs;
                                   all: one thread for each core of the request
  --gpu-threads N                 Threads of the GPU run while its fields are on the device (default: 1)
  --gpu-budget BYTES              Device memory the GPU run may hold, e.g. 16G (default: what is free)
  --repeats N --warmups N          Defaults: 7 measured, 1 warmup
  --arch ARCH                     Default: auto, detected on the worker GPU
  -o, --output-dir DIR             Logs/results (default: results/runs/NODE-TIME-PRECISION[-GRID][-sSTEPS][-fast],
                                   with dev and the case before the precision unless they are master and channel)
  --work-dir DIR                   Writable work (default: OUTPUT/work)
  --runtime auto|apptainer|native  Default: auto
  --sif FILE                      Or SIF_FILE; auto uses it when available
  -p, --partition NAME            Presets: hopper01=gpu-ffa-gpulab, bw01=ffa-gpulab
  -A, --account NAME              Optional SLURM account
  -c, --cpus N|all --mem SIZE      Defaults: 8 CPUs, 32G; CPUs cover jobs/threads; all: every CPU of the node
  -t, --time HH:MM:SS --gpus N     Defaults: 01:30:00 (natural channel: 02:00:00), 1 GPU
  --no-wait                       Submit without sbatch --wait
  --interactive                   Run on the allocated node via srun
  --dry-run                       Create/print the quoted job script only
  -h, --help
EOF
}
fail() { echo "ERROR: $*" >&2; exit 2; }
value() { [[ $# -ge 2 && -n "$2" ]] || fail "missing value for $1"; }
positive() { [[ "$2" =~ ^[1-9][0-9]*$ ]] || fail "$1 must be a positive integer"; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --elmm) value "$@"; elmm="$2"; shift 2 ;;
        --case) value "$@"; case_name="$2"; shift 2 ;;
        --experiment) value "$@"; [[ "$2" == resident ]] || fail "experiment must be resident"; shift 2 ;;
        --deps) value "$@"; deps="$2"; shift 2 ;;
        --solver) value "$@"; solver="$2"; shift 2 ;;
        --cache) value "$@"; cache="$2"; shift 2 ;;
        --config) value "$@"; config="$2"; shift 2 ;;
        --precision) value "$@"; precision="$2"; shift 2 ;;
        --fast-fp) fast_fp=1; shift ;;
        --nsys) nsys=1; shift ;;
        --nsys-steps) value "$@"; nsys=1; nsys_steps="$2"; shift 2 ;;
        --grid) value "$@"; grid="$2"; shift 2 ;;
        --domain-size) value "$@"; domain_size="$2"; shift 2 ;;
        --steps) value "$@"; steps="$2"; shift 2 ;;
        --end-time) value "$@"; end_time="$2"; shift 2 ;;
        --cfl) value "$@"; cfl="$2"; shift 2 ;;
        --advection) value "$@"; advection="$2"; shift 2 ;;
        --re) value "$@"; re_number="$2"; shift 2 ;;
        --timeout) value "$@"; timeout="$2"; shift 2 ;;
        --build-timeout) value "$@"; build_timeout="$2"; shift 2 ;;
        --threads) value "$@"; threads="$2"; shift 2 ;;
        --gpu-threads) value "$@"; gpu_threads="$2"; shift 2 ;;
        --gpu-budget) value "$@"; gpu_budget="$2"; shift 2 ;;
        --jobs) value "$@"; jobs="$2"; jobs_explicit=1; shift 2 ;;
        --repeats) value "$@"; repeats="$2"; shift 2 ;;
        --warmups) value "$@"; warmups="$2"; shift 2 ;;
        --arch) value "$@"; arch="$2"; shift 2 ;;
        -o|--output|--output-dir) value "$@"; output="$2"; shift 2 ;;
        --work-dir) value "$@"; work="$2"; shift 2 ;;
        --runtime) value "$@"; runtime="$2"; shift 2 ;;
        --sif) value "$@"; sif="$2"; shift 2 ;;
        -p|--partition) value "$@"; partition="$2"; shift 2 ;;
        -A|--account) value "$@"; account="$2"; shift 2 ;;
        -c|--cpus) value "$@"; cpus="$2"; shift 2 ;;
        --mem) value "$@"; memory="$2"; shift 2 ;;
        -t|--time) value "$@"; time_limit="$2"; shift 2 ;;
        --gpus) value "$@"; gpus="$2"; shift 2 ;;
        --no-wait|--background) wait_job=0; shift ;;
        --wait) wait_job=1; shift ;;
        --interactive) interactive=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        --) shift; extra=("$@"); break ;;
        -*) fail "unknown option $1" ;;
        *) [[ -z "$node" ]] || fail "unexpected argument $1 (use -- for workflow arguments)"; node="$1"; shift ;;
    esac
done
for argument in "${extra[@]}"; do
    case "${argument%%=*}" in
        --elmm|--case|--config|--precision|--fast-fp|--nsys|--nsys-steps|--grid|--domain-size|--steps|--end-time|--cfl|--advection|--re|--timeout|--build-timeout|--threads|--gpu-threads|--gpu-budget|--jobs|--repeats|--warmups|--arch|--output-dir|--output|-o|--work-dir|--app-root|--vkfft|--solver|--cache)
            fail "use ${argument%%=*} before -- so resource and container paths can be checked" ;;
    esac
done
[[ -n "$node" && "$node" =~ ^[A-Za-z0-9_.-]+$ ]] || fail "one valid SLURM node is required"
if [[ -z "$time_limit" ]]; then
    time_limit=01:30:00
    if [[ "$case_name" == channel && -z "$steps" && -z "$config" && \
          ( -z "$precision" || "$precision" == dp ) && -z "$grid" && -z "$domain_size" && \
          -z "$end_time" && -z "$cfl" && -z "$advection" && -z "$re_number" ]]; then
        time_limit=02:00:00
    fi
fi
[[ -z "$precision" || "$precision" == dp || "$precision" == sp ]] || fail "--precision must be dp or sp"
[[ -z "$advection" || "$advection" == 2 || "$advection" == 4 || "$advection" == 5 || "$advection" == 6 ]] || \
    fail "--advection must be 2, 4, 5 or 6"
[[ -z "$timeout" ]] || positive timeout "$timeout"
[[ -z "$build_timeout" ]] || positive build-timeout "$build_timeout"
[[ "$elmm" == master || "$elmm" == dev ]] || fail "elmm must be master or dev"
[[ "$case_name" == channel-simple || "$case_name" == channel ]] || fail "case must be channel-simple or channel"
[[ -z "$deps" ]] || deps="$(cd -- "$deps" && pwd -P)"
if [[ -n "$solver" ]]; then
    [[ -d "$solver" ]] || fail "Poisson solver checkout is missing: $solver"
    solver="$(cd -- "$solver" && pwd -P)"
fi
[[ "$runtime" == auto || "$runtime" == apptainer || "$runtime" == native ]] || fail "runtime must be auto, apptainer or native"
# The CPUs and the cores of the node, as Slurm counts them; nothing where sinfo does not say.
node_size() {
    local c x y
    read -r c x y _ < <(sinfo -h -N -n "$1" -o '%c %X %Y %Z' 2>/dev/null) || true
    [[ "$c" =~ ^[0-9]+$ && "$x" =~ ^[0-9]+$ && "$y" =~ ^[0-9]+$ ]] || return 0
    # Slurm's CPUs are hardware threads where it counts more of them than the node has cores.
    if (( c > x * y )); then echo "$c $((x * y))"; else echo "$c $c"; fi
}
if [[ "$cpus" == all || "$threads" == all ]]; then
    read -r node_cpus node_cores < <(node_size "$node") || true
    if [[ "$cpus" == all ]]; then
        [[ -n "${node_cpus:-}" ]] || fail "sinfo does not say how many CPUs $node has; give --cpus N"
        cpus="$node_cpus"
    fi
    if [[ "$threads" == all ]]; then
        # One thread for each core: the node's where the request is the whole node.
        if [[ -n "${node_cpus:-}" && "$cpus" == "$node_cpus" ]]; then threads="$node_cores"; else threads="$cpus"; fi
    fi
fi
jobs="${jobs:-$cpus}"
for name in threads gpu_threads jobs repeats cpus gpus; do positive "$name" "${!name}"; done
[[ "$warmups" =~ ^(0|[1-9][0-9]*)$ ]] || fail "warmups must be a nonnegative integer"
[[ -z "$gpu_budget" || "$gpu_budget" =~ ^[1-9][0-9]*[KkMmGg]?$ ]] || fail "gpu-budget must be a count of bytes, optionally with K, M or G"
[[ -z "$steps" ]] || positive steps "$steps"
[[ -z "$nsys_steps" ]] || positive nsys-steps "$nsys_steps"
(( cpus >= jobs && cpus >= threads && cpus >= gpu_threads )) || fail "cpus must cover both jobs and runtime threads"
[[ "$arch" =~ ^(auto|native|(sm_)?[0-9]+[af]?)$ ]] || fail "invalid CUDA architecture"
[[ -n "$partition" ]] || case "$node" in
    hopper01) partition=gpu-ffa-gpulab ;;
    bw01) partition=ffa-gpulab ;;
    *) fail "--partition is required for node $node" ;;
esac
workspace="$(cd -- "$workspace" && pwd -P)"
[[ -x "$workspace/containers/entrypoint.sh" ]] || fail "workspace entrypoint is missing"
if [[ -n "$deps" ]]; then
    [[ -f "$deps/elmm/src/SConstruct" || -f "$deps/ELMM/src/SConstruct" ]] || \
        fail "ELMM dependency checkout is missing in $deps; prepare the pinned checkouts as described in containers/README.md"
    [[ -f "$deps/PoisFFT/src/SConstruct" ]] || \
        fail "PoisFFT dependency checkout is missing in $deps; prepare the pinned checkouts as described in containers/README.md"
    [[ -f "$deps/VkFFT/vkFFT/vkFFT.h" ]] || \
        fail "VkFFT dependency checkout is missing in $deps; prepare the pinned checkouts as described in containers/README.md"
fi
# Without --solver the run checks out the revision that ELMM's description pins.
for source in CMakeLists.txt dependencies.lock.json src/device_api.cpp include/poisson-solver/device_api.h; do
    [[ -z "$solver" || -f "$solver/$source" ]] || \
        fail "Poisson solver checkout is incomplete: $solver/$source; select a complete --solver checkout"
done
[[ -z "$config" ]] || config="$(cd -- "$config" && pwd -P)"
if [[ -z "$output" ]]; then
    # What the run is, in its name: bw01-20261210T174821Z-sp-256x256x64-s300-fast
    run_name="$node-$(date -u +%Y%m%dT%H%M%SZ)"
    [[ "$elmm" == master ]] || run_name+="-$elmm"
    [[ "$case_name" == channel ]] || run_name+="-$case_name"
    run_name+="-${precision:-dp}${grid:+-${grid//,/x}}${steps:+-s$steps}"
    (( ! fast_fp )) || run_name+="-fast"
    output="$workspace/results/runs/$run_name"
fi
mkdir -p -- "$output"
output="$(cd -- "$output" && pwd -P)"
work="$(realpath -m -- "${work:-$output/work}")"
sif="$(realpath -m -- "$sif")"
cache="$(realpath -m -- "${cache:-$workspace/.cache}")"
job_script="$output/submit-$node.sh"
[[ ! -e "$job_script" ]] || fail "existing job script must remain immutable: $job_script"
workflow=(resident --elmm "$elmm" --case "$case_name" --threads "$threads")
jobs_index=$((${#workflow[@]} + 1))
workflow+=(--jobs "$jobs" --repeats "$repeats" --warmups "$warmups" --arch "$arch" --gpu-threads "$gpu_threads")
[[ -z "$gpu_budget" ]] || workflow+=(--gpu-budget "$gpu_budget")
config_index=-1
if [[ -n "$config" ]]; then
    config_index=$((${#workflow[@]} + 1))
    workflow+=(--config "$config")
fi
[[ -z "$steps" ]] || workflow+=(--steps "$steps")
[[ -z "$precision" ]] || workflow+=(--precision "$precision")
(( ! fast_fp )) || workflow+=(--fast-fp)
(( ! nsys )) || workflow+=(--nsys)
[[ -z "$nsys_steps" ]] || workflow+=(--nsys-steps "$nsys_steps")
[[ -z "$grid" ]] || workflow+=(--grid "$grid")
[[ -z "$domain_size" ]] || workflow+=(--domain-size "$domain_size")
[[ -z "$end_time" ]] || workflow+=(--end-time "$end_time")
[[ -z "$cfl" ]] || workflow+=(--cfl "$cfl")
[[ -z "$advection" ]] || workflow+=(--advection "$advection")
[[ -z "$re_number" ]] || workflow+=(--re "$re_number")
[[ -z "$timeout" ]] || workflow+=(--timeout "$timeout")
[[ -z "$build_timeout" ]] || workflow+=(--build-timeout "$build_timeout")
workflow+=("${extra[@]}")

# Keep resource requests in the batch file, as in the original launcher. Slurm
# site/user SBATCH_* settings can override these defaults; CLI requests cannot.
slurm_directive() {
    local argument="$2"
    [[ "$argument" != *$'\n'* && "$argument" != *$'\r'* ]] || fail "invalid Slurm $1 value"
    argument="${argument//\\/\\\\}"
    argument="${argument//\"/\\\"}"
    printf '#SBATCH --%s="%s"\n' "$1" "$argument"
}

# %q preserves spaces and shell metacharacters without interpolating user text.
(
    set -o noclobber
    {
        printf '%s\n' '#!/usr/bin/env bash'
        slurm_directive job-name "elmm-$node"
        slurm_directive nodelist "$node"
        slurm_directive partition "$partition"
        slurm_directive gpus "$gpus"
        slurm_directive cpus-per-task "$cpus"
        slurm_directive mem "$memory"
        slurm_directive time "$time_limit"
        slurm_directive output "$output/slurm-%j.out"
        slurm_directive error "$output/slurm-%j.err"
        [[ -z "$account" ]] || slurm_directive account "$account"
        printf '%s\n' 'set -euo pipefail'
        printf 'workspace=%q\noutput=%q\nwork=%q\nsif=%q\nruntime=%q\nconfig=%q\nconfig_index=%q\n' \
            "$workspace" "$output" "$work" "$sif" "$runtime" "$config" "$config_index"
        printf 'deps=%q\nsolver=%q\ncache=%q\nnsys=%q\n' "$deps" "$solver" "$cache" "$nsys"
        printf 'jobs_index=%q\njobs_explicit=%q\n' "$jobs_index" "$jobs_explicit"
        printf 'workflow=('; printf ' %q' "${workflow[@]}"; printf ' )\n'
        cat <<'EOF'
printf 'Worker: %s\nJob ID: %s\nOutput directory: %s\nWork directory: %s\n' \
    "${SLURMD_NODENAME:-${HOSTNAME:-unknown}}" "${SLURM_JOB_ID:-interactive}" "$output" "$work"
report_path="$output/resident/report.json"
if [[ -n "$solver" ]]; then export SOLVER_ROOT="$solver"; else unset SOLVER_ROOT; fi
if [[ -n "$deps" ]]; then export DEPS_ROOT="$deps"; else unset DEPS_ROOT; fi
# Downloads (source repositories, the native run's Python packages) stay here for later runs.
mkdir -p -- "$cache"
export CACHE_ROOT="$cache"
trap 'printf "Job exit status: %s\nResults and logs: %s\nModule setup log: %s/modules.log\nReport: %s\n" "$?" "$output" "$output" "$report_path"' EXIT
if [[ "$jobs_explicit" == 0 && "${SLURM_CPUS_PER_TASK:-}" =~ ^[1-9][0-9]*$ ]] && \
        (( SLURM_CPUS_PER_TASK < workflow[jobs_index] )); then
    workflow[jobs_index]="$SLURM_CPUS_PER_TASK"
fi
printf 'Allocated CPUs: %s\nBuild jobs: %s\n' "${SLURM_CPUS_PER_TASK:-scheduler default}" "${workflow[jobs_index]}"

# Restore the cluster module setup before deciding whether Apptainer is present.
module_log="$output/modules.log"
printf 'Module setup log: %s\n' "$module_log"
: > "$module_log"
if ! type module >/dev/null 2>&1 && [[ -f /etc/profile.d/modules.sh ]]; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh >> "$module_log" 2>&1 || true
fi
if type module >/dev/null 2>&1; then
    load_module() {
        printf '\n$ module load %s\n' "$1" >> "$module_log"
        # Redirect in this shell: module loads must retain their PATH/library changes.
        if module load "$1" >> "$module_log" 2>&1; then
            printf 'Loaded module: %s\n' "$1"
            return 0
        fi
        printf 'Module unavailable: %s (details: %s)\n' "$1" "$module_log"
        return 1
    }
    echo 'Loading cluster modules: apptainer, cuda, gcc, Python...'
    load_module apptainer || true
    load_module cuda || true
    if [[ "$nsys" == 1 ]]; then
        load_module nsight-systems || load_module nsys || true
    fi
    load_module gcc || true
    load_module python3.12 || load_module python/3.12 || load_module python-3.12 || true
    printf '\n$ module list\n' >> "$module_log"
    module list >> "$module_log" 2>&1 || true
else
    printf 'Environment modules unavailable; using inherited tools.\n' >> "$module_log"
fi
if [[ "$runtime" == auto ]]; then
    if [[ -f "$sif" ]] && { command -v apptainer >/dev/null || command -v singularity >/dev/null; }; then
        runtime=apptainer
    else
        runtime=native
    fi
fi
mkdir -p -- "$work"
if [[ "$runtime" == apptainer ]]; then
    printf 'Running with Apptainer image: %s\n' "$sif"
    case "$work$config$workspace$output$cache" in
        *:*|*,*) echo 'ERROR: Apptainer bind paths cannot contain colon or comma.' >&2; exit 2 ;;
    esac
    case "$work" in
        "$output"/*) container_work="/output/${work#"$output"/}" ;;
        *) container_work=/work ;;
    esac
    binds="$work:$container_work"
    if [[ -n "$config" ]]; then
        container_config="/container-config/${config##*/}"
        binds+=",$config:$container_config:ro"
        workflow[config_index]="$container_config"
    fi
    export APPTAINER_BINDPATH="${APPTAINER_BINDPATH:+$APPTAINER_BINDPATH,}$binds"
    export SINGULARITY_BINDPATH="${SINGULARITY_BINDPATH:+$SINGULARITY_BINDPATH,}$binds"
    env OUTPUT_DIR="$output" WORKSPACE_ROOT="$workspace" SIF_FILE="$sif" \
        "$workspace/containers/run-apptainer.sh" "${workflow[@]}" \
        --output-dir /output --work-dir "$container_work"
    exit 0
fi
if [[ -z "${PYTHON:-}" ]]; then
    for candidate in python3.12 /usr/bin/python3.12 /usr/local/bin/python3.12 python3.13 python3.14 python3; do
        if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 12))' >/dev/null 2>&1; then
            export PYTHON="$candidate"
            break
        fi
    done
fi
if [[ -z "${PYTHON:-}" ]] || ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    echo 'ERROR: Native compiler execution requires Python 3.12+; load its module or set PYTHON.' >&2
    exit 2
fi
printf 'Running natively; compiler Python: %s\n' "$PYTHON"
if [[ -z "${FC:-}" ]] && command -v gfortran-15 >/dev/null; then
    export FC=gfortran-15
fi
env WORKSPACE_ROOT="$workspace" WORK_DIR="$work" \
    "$workspace/containers/entrypoint.sh" "${workflow[@]}" \
    --output-dir "$output" --work-dir "$work"
EOF
    } > "$job_script"
)
chmod +x "$job_script"
printf 'Target node: %s\nPartition: %s\nAccount: %s\n' "$node" "$partition" "${account:-site default}"
printf 'Experiment: resident\n'
if [[ -z "$deps" ]]; then
    printf 'Pinned ELMM, PoisFFT and VkFFT sources will be checked out in the work directory on the worker,\n'
    printf 'from copies in the source cache that are fetched from upstream only when they lack the pinned commit.\n'
fi
printf 'Cache: %s\n' "$cache"
printf 'Batch defaults: %s CPUs, %s memory, %s GPU(s), %s wall time\n' "$cpus" "$memory" "$gpus" "$time_limit"
printf 'Output directory: %s\nWork directory: %s\nJob script: %s\n' "$output" "$work" "$job_script"
printf 'Report: %s/resident/report.json\nFigures: %s/resident/figures\nBuild log: %s/resident/build.log\n' \
    "$output" "$output" "$output"
if (( nsys )); then
    printf 'Nsight Systems: %s/resident/nsys\n' "$output"
fi
printf 'Module setup log: %s/modules.log\n' "$output"
printf 'Slurm logs: %s/slurm-<job-id>.out and .err\n' "$output"
if (( interactive )); then
    submission=(srun --nodelist="$node" --partition="$partition" --gpus="$gpus"
                --cpus-per-task="$cpus" --mem="$memory" --time="$time_limit")
    [[ -z "$account" ]] || submission+=(--account="$account")
    submission+=(bash "$job_script")
else
    submission=(sbatch --parsable)
    (( ! wait_job )) || submission+=(--wait)
    submission+=("$job_script")
fi
if (( dry_run )); then
    cat "$job_script"
    printf 'Submission command:'; printf ' %q' "${submission[@]}"; printf '\n'
    exit 0
fi
command -v "${submission[0]}" >/dev/null || fail "${submission[0]} is unavailable; use --dry-run or invoke entrypoint.sh locally"
# Workers reach the internet slowly and unreliably: fetch the pinned sources into the cache from here first.
# What this cannot fetch, the job fetches itself.
pinned=()
[[ -n "$deps" ]] || pinned+=(elmm PoisFFT VkFFT)
[[ -n "$solver" ]] || pinned+=(solver)
if (( ${#pinned[@]} )); then
    cacher=""
    for candidate in python3.13 python3.12 python3.11 python3; do
        if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
            cacher="$candidate"
            break
        fi
    done
    if [[ -z "$cacher" ]] || ! command -v git >/dev/null; then
        echo 'Source cache not filled before submission (that needs git and Python 3.11+); the job fetches what it lacks.'
    elif ! "$cacher" "$workspace/containers/source_cache.py" --cache "$cache" \
            "$workspace/benchmarks/elmm/$elmm.toml" "${pinned[@]}"; then
        echo 'WARNING: filling the source cache failed here; the job fetches what it lacks.' >&2
    fi
fi
if (( interactive )); then
    exec "${submission[@]}"
fi
echo "Submitting Slurm job on $node..."
status=0
submitted="$("${submission[@]}")" || status=$?
[[ -z "$submitted" ]] || printf '%s\n' "$submitted"
job_id="${submitted%%;*}"
if [[ "$job_id" =~ ^[0-9]+$ ]]; then
    printf 'Job ID: %s\nLog files: %s/slurm-%s.out\n           %s/slurm-%s.err\n' \
        "$job_id" "$output" "$job_id" "$output" "$job_id"
    printf 'Status: squeue -j %s\nFollow log: tail -f %q\nCancel: scancel %s\n' \
        "$job_id" "$output/slurm-$job_id.out" "$job_id"
fi
printf 'Submission/job exit status: %s\nResults: %s\n' "$status" "$output"
exit "$status"

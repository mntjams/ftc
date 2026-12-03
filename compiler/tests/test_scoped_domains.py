"""Device workspace claimed in a context's budget and checked foreign GPU transactions."""

from __future__ import annotations

import ctypes as c
import json
import shutil
import subprocess

import pytest

from compiler.tests.test_scoped_runtime import (
    RUNTIME,
    SIZE,
    TOKEN,
    Access,
    Layout,
    Scope,
    Stats,
    access,
)

pytestmark = pytest.mark.native


class Binding(c.Structure):
    _fields_ = [
        ("buffer", TOKEN),
        ("type", c.c_uint32),
        ("rank", c.c_uint32),
        ("element_bytes", SIZE),
        ("access", Access),
    ]


class View(c.Structure):
    _fields_ = [
        ("buffer", TOKEN),
        ("generation", TOKEN),
        ("type", c.c_uint32),
        ("rank", c.c_uint32),
        ("element_bytes", SIZE),
        ("bytes", SIZE),
        ("extents", c.POINTER(SIZE)),
        ("strides", c.POINTER(SIZE)),
        ("lower_bounds", c.POINTER(c.c_int64)),
        ("device", c.c_void_p),
    ]


class Call(c.Structure):
    _fields_ = [
        ("version", c.c_uint32),
        ("reserved", c.c_uint32),
        ("bindings", c.POINTER(Binding)),
        ("binding_count", SIZE),
        ("workspace_lease", TOKEN),
        ("workspace_bytes", SIZE),
    ]


class Report(c.Structure):
    _fields_ = [
        ("version", c.c_uint32),
        ("status", c.c_int32),
        ("started", c.c_uint32),
        ("committed", c.c_uint32),
    ]


Worker = c.CFUNCTYPE(
    c.c_int, c.c_void_p, c.POINTER(View), SIZE, c.c_void_p, c.POINTER(c.c_int)
)


@pytest.fixture(scope="module")
def domain_runtime(tmp_path_factory):
    directory = tmp_path_factory.mktemp("domain_runtime")
    compiler = shutil.which("g++-14") or shutil.which("g++")
    if not compiler:
        pytest.skip("g++ unavailable")
    target = directory / "runtime.so"
    command = [
        compiler,
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-shared",
        "-pthread",
        "-fopenmp",
        "-DFORT_SCOPE_CPU_TEST",
        "-x",
        "c++",
        str(RUNTIME / "scoped_runtime.cu"),
        "-o",
        str(target),
    ]
    built = subprocess.run(command, capture_output=True, text=True, timeout=90)
    assert built.returncode == 0, built.stderr
    lib = c.CDLL(str(target))
    lib.fort_scope_error.restype = c.c_char_p
    signatures = {
        "create": [c.c_int, c.POINTER(TOKEN)],
        "domain_device_get_v1": [TOKEN, c.POINTER(c.c_int)],
        "domain_workspace_reserve_v1": [TOKEN, SIZE, c.POINTER(TOKEN)],
        "domain_workspace_resize_v1": [TOKEN, TOKEN, SIZE],
        "domain_workspace_release_v1": [TOKEN, TOKEN],
        "register": [
            TOKEN,
            TOKEN,
            TOKEN,
            c.POINTER(Layout),
            c.c_int,
            c.POINTER(TOKEN),
        ],
        "layout_get": [TOKEN, TOKEN, c.POINTER(Layout)],
        "set_device_budget": [TOKEN, SIZE],
        "device_begin": [
            TOKEN,
            TOKEN,
            c.POINTER(Access),
            c.POINTER(c.c_void_p),
        ],
        "host_begin": [TOKEN, TOKEN, c.POINTER(Access)],
        "device_end": [TOKEN, TOKEN],
        "host_end": [TOKEN, TOKEN],
        "cancel_access": [TOKEN, TOKEN],
        "retire_v1": [TOKEN, TOKEN],
        "close": [TOKEN],
        "wait": [TOKEN],
        "stats_get": [TOKEN, c.POINTER(Stats)],
        "external_execute_v1": [
            TOKEN,
            c.POINTER(Call),
            Worker,
            c.c_void_p,
            c.POINTER(Report),
        ],
    }
    for name, signature in signatures.items():
        function = getattr(lib, "fort_scope_" + name)
        function.argtypes, function.restype = signature, c.c_int
    lib.fort_scope_trace_set_v1.argtypes = [
        TOKEN,
        c.c_uint32,
        c.c_char_p,
        c.c_char_p,
        c.c_void_p,
    ]
    lib.fort_scope_trace_set_v1.restype = None
    return lib


def execute(scope, bindings, worker, *, lease=0, workspace=0):
    packed = (Binding * len(bindings))(*bindings)
    descriptor = Call(1, 0, packed, len(bindings), lease, workspace)
    callback, report = Worker(worker), Report()
    status = scope.lib.fort_scope_external_execute_v1(
        scope.handle, c.byref(descriptor), callback, None, c.byref(report)
    )
    return status, report


def binding(handle, effects):
    return Binding(handle, 2, 1, 8, effects)


def test_ordinal_query_is_metadata_only_and_stale_after_close(domain_runtime):
    scope = Scope.__new__(Scope)
    scope.lib, scope.handle, scope.references = domain_runtime, TOKEN(), []
    scope.check(domain_runtime.fort_scope_create(3, c.byref(scope.handle)))
    ordinal = c.c_int(-1)
    scope.check(
        domain_runtime.fort_scope_domain_device_get_v1(
            scope.handle, c.byref(ordinal)
        )
    )
    assert ordinal.value == 3
    assert bytes(scope.stats()) == bytes(Stats())
    scope.close()
    assert (
        domain_runtime.fort_scope_domain_device_get_v1(
            scope.handle, c.byref(ordinal)
        )
        == 2
    )


def test_storage_retirement_and_aba_never_reuse_handles_or_definitions(
    domain_runtime,
):
    host = (c.c_double * 4)(1, 2, 3, 4)
    scope = Scope(domain_runtime)
    status, old = scope.register(host, [4])
    scope.check(status)
    scope.check(domain_runtime.fort_scope_retire_v1(scope.handle, old))
    status, new = scope.register(host, [4], generation=2, initialized=False)
    scope.check(status)
    assert new.value != old.value
    pointer = c.c_void_p()
    assert (
        domain_runtime.fort_scope_device_begin(
            scope.handle, old, c.byref(access(flags=1)), c.byref(pointer)
        )
        == 2
    )
    assert (
        domain_runtime.fort_scope_device_begin(
            scope.handle, new, c.byref(access(flags=1)), c.byref(pointer)
        )
        == 7
    )
    assert scope.register(host, [4], generation=1)[0] == 2
    scope.close()


def test_workspace_claims_share_exact_payload_budget_and_hold_close(
    domain_runtime,
):
    scope = Scope(domain_runtime)
    scope.check(domain_runtime.fort_scope_set_device_budget(scope.handle, 96))
    lease = TOKEN()
    scope.check(
        domain_runtime.fort_scope_domain_workspace_reserve_v1(
            scope.handle, 64, c.byref(lease)
        )
    )
    host = (c.c_double * 8)(*range(8))
    status, handle = scope.register(host, [8])
    scope.check(status)
    pointer = c.c_void_p()
    assert (
        domain_runtime.fort_scope_device_begin(
            scope.handle, handle, c.byref(access(flags=1)), c.byref(pointer)
        )
        == 4
    )
    assert scope.stats().allocations == 0
    scope.check(
        domain_runtime.fort_scope_domain_workspace_resize_v1(
            scope.handle, lease, 32
        )
    )
    scope.gpu(handle, access(flags=1))
    scope.gpu_end(handle)
    assert (
        domain_runtime.fort_scope_domain_workspace_resize_v1(
            scope.handle, lease, 33
        )
        == 4
    )
    assert domain_runtime.fort_scope_close(scope.handle) == 8
    other = Scope(domain_runtime)
    assert (
        domain_runtime.fort_scope_domain_workspace_release_v1(
            other.handle, lease
        )
        == 2
    )
    other.close()
    scope.check(
        domain_runtime.fort_scope_domain_workspace_release_v1(
            scope.handle, lease
        )
    )
    assert (
        domain_runtime.fort_scope_domain_workspace_release_v1(
            scope.handle, lease
        )
        == 2
    )
    scope.close()


def test_contexts_never_adopt_foreign_buffer_handles(domain_runtime):
    owner, foreign = Scope(domain_runtime), Scope(domain_runtime)
    host = (c.c_double * 2)(7, 9)
    status, owned = owner.register(host, [2])
    owner.check(status)
    # Equal host address/identity/generation does not grant access across
    # contexts. There is deliberately no global pointer-to-replica cache.
    status, handle = foreign.register(host, [2])
    foreign.check(status)
    assert handle.value != owned.value
    assert (
        domain_runtime.fort_scope_host_begin(
            foreign.handle, owned, c.byref(access(flags=1))
        )
        == 2
    )
    assert (
        domain_runtime.fort_scope_host_begin(
            owner.handle, handle, c.byref(access(flags=1))
        )
        == 2
    )
    owner.close()
    foreign.close()


def test_external_typed_partial_effects_and_workspace_are_checked(
    domain_runtime,
):
    scope = Scope(domain_runtime)
    source, output = (c.c_double * 6)(*range(6)), (c.c_double * 6)(*([-99] * 6))
    status, a = scope.register(source, [6], lower=[-3], generation=11)
    scope.check(status)
    status, b = scope.register(output, [6], identity=2, initialized=False)
    scope.check(status)
    box = [([1], [5])]
    bindings = [
        binding(a, access(read=box)),
        binding(b, access(write=box, overwrite=box)),
    ]
    observations = []

    def worker(_user, views, count, stream, started):
        observations.append(
            (
                count,
                stream,
                views[0].generation,
                views[0].extents[0],
                views[0].strides[0],
                views[0].lower_bounds[0],
                views[1].bytes,
            )
        )
        started[0] = 1
        av, bv = [
            c.cast(views[i].device, c.POINTER(c.c_double)) for i in range(2)
        ]
        for i in range(1, 5):
            bv[i] = 3 * av[i]
        return 0

    lease = TOKEN()
    scope.check(
        domain_runtime.fort_scope_domain_workspace_reserve_v1(
            scope.handle, 24, c.byref(lease)
        )
    )
    status, report = execute(
        scope, bindings, worker, lease=lease.value, workspace=25
    )
    assert status == 4
    assert observations == []
    status, report = execute(
        scope, bindings, worker, lease=lease.value, workspace=24
    )
    scope.check(status)
    assert (
        report.version,
        report.status,
        report.started,
        report.committed,
    ) == (1, 0, 1, 1)
    assert observations == [(2, None, 11, 6, 8, -3, 48)]
    assert list(output) == [-99] * 6
    scope.cpu_begin(b, access(read=box))
    scope.cpu_end(b)
    assert list(output) == [-99, 3, 6, 9, 12, -99]
    assert (scope.stats().upload_bytes, scope.stats().download_bytes) == (
        32,
        32,
    )
    assert scope.stats().launches == 0, (
        "opaque provider kernel counts must not be fabricated"
    )
    scope.check(
        domain_runtime.fort_scope_domain_workspace_release_v1(
            scope.handle, lease
        )
    )
    scope.close()


@pytest.mark.parametrize("invalid", ["type", "rank", "duplicate", "undefined"])
def test_external_preflight_rejects_before_callback_and_preserves_prepared_access(
    domain_runtime, invalid
):
    scope = Scope(domain_runtime)
    host = (c.c_double * 4)(1, 2, 3, 4)
    status, handle = scope.register(
        host, [4], initialized=invalid != "undefined"
    )
    scope.check(status)
    effects = access(flags=1)
    item = binding(handle, effects)
    bindings, calls = [item], []
    expected = 1
    if invalid == "type":
        item.type = 1
    elif invalid == "rank":
        item.rank = 2
    elif invalid == "duplicate":
        bindings.append(item)
        expected = 3
    else:
        expected = 7

    def worker(_user, _views, _count, _stream, started):
        calls.append(True)
        started[0] = 1
        return 0

    status, report = execute(scope, bindings, worker)
    assert status == expected
    assert (report.started, report.committed) == (0, 0)
    assert calls == []
    assert scope.stats().allocations == 0
    if invalid != "undefined":
        scope.gpu(handle, effects)
        status, report = execute(scope, [binding(handle, effects)], worker)
        assert status == 8
        assert domain_runtime.fort_scope_close(scope.handle) == 8
        scope.gpu_end(handle)
    scope.close()


def test_external_checked_rejection_grants_no_output_definitions_and_allows_host_recovery(
    domain_runtime,
):
    scope = Scope(domain_runtime)
    host = (c.c_double * 4)(*([-8] * 4))
    status, handle = scope.register(host, [4], initialized=False)
    scope.check(status)

    def reject(_user, _views, _count, _stream, started):
        started[0] = 0
        return 4

    status, report = execute(scope, [binding(handle, access(flags=6))], reject)
    assert status == report.status == 4
    assert (report.started, report.committed) == (0, 0)
    assert (
        domain_runtime.fort_scope_host_begin(
            scope.handle, handle, c.byref(access(flags=1))
        )
        == 7
    )
    scope.cpu_begin(handle, access(flags=6))
    for i in range(4):
        host[i] = 2 * i
    scope.cpu_end(handle)
    scope.close()
    assert list(host) == [0, 2, 4, 6]


@pytest.mark.parametrize(
    "mode",
    [
        "submitted_failure",
        "missing_marker",
        "success_without_submission",
        "execution_failure",
        "commit_failure",
    ],
)
def test_external_uncertain_or_started_failure_poison_context_without_publication_or_replay(
    domain_runtime, monkeypatch, mode
):
    scope = Scope(domain_runtime)
    host = (c.c_double * 4)(1, 2, 3, 4)
    status, handle = scope.register(host, [4])
    scope.check(status)
    calls = []

    def fail(_user, views, _count, _stream, started):
        calls.append(True)
        if mode in {"submitted_failure", "commit_failure"}:
            started[0] = 1
            c.cast(views[0].device, c.POINTER(c.c_double))[0] = 1000
            return 4 if mode == "submitted_failure" else 0
        if mode == "missing_marker":
            return 0
        started[0] = 0
        return 0 if mode == "success_without_submission" else 6

    if mode == "commit_failure":
        monkeypatch.setenv("FORT_SCOPE_TEST_FAIL_EXTERNAL_COMMIT", "1")
    status, report = execute(scope, [binding(handle, access(flags=3))], fail)
    assert status == report.status == 6
    assert report.committed == 0
    assert len(calls) == 1
    assert domain_runtime.fort_scope_wait(scope.handle) == 6
    assert domain_runtime.fort_scope_close(scope.handle) == 6
    status, _report = execute(scope, [binding(handle, access(flags=3))], fail)
    assert status == 6
    assert len(calls) == 1
    assert list(host) == [1, 2, 3, 4]


def test_failed_context_still_takes_back_provider_workspace(domain_runtime):
    scope = Scope(domain_runtime)
    lease = TOKEN()
    scope.check(
        domain_runtime.fort_scope_domain_workspace_reserve_v1(
            scope.handle, 16, c.byref(lease)
        )
    )
    host = (c.c_double * 2)(1, 2)
    status, handle = scope.register(host, [2])
    scope.check(status)

    def fail(_user, _views, _count, _stream, started):
        started[0] = 1
        return 6

    status, _report = execute(
        scope,
        [binding(handle, access(flags=3))],
        fail,
        lease=lease.value,
        workspace=16,
    )
    assert status == 6
    other = TOKEN()
    assert (
        domain_runtime.fort_scope_domain_workspace_reserve_v1(
            scope.handle, 16, c.byref(other)
        )
        == 6
    )
    # Release is permitted after failure, once the provider has completed its
    # own destruction. Runtime cleanup cannot pretend it owns provider bytes.
    scope.check(
        domain_runtime.fort_scope_domain_workspace_release_v1(
            scope.handle, lease
        )
    )
    assert domain_runtime.fort_scope_close(scope.handle) == 6
    assert list(host) == [1, 2]


def test_empty_external_request_never_touches_storage(domain_runtime):
    scope = Scope(domain_runtime)
    calls = []

    def worker(_user, _views, _count, _stream, _started):
        calls.append(True)
        return 0

    status, report = execute(scope, [], worker)
    scope.check(status)
    assert (report.status, report.started, report.committed) == (0, 0, 0)
    assert calls == []
    assert bytes(scope.stats()) == bytes(Stats())
    scope.close()


def test_close_publishes_and_keeps_explicit_source_attribution(
    domain_runtime, monkeypatch, capfd
):
    monkeypatch.setenv("FORT_RUNTIME_TRACE", "1")
    scope = Scope(domain_runtime)
    identity = b"a" * 64
    domain_runtime.fort_scope_trace_set_v1(
        scope.handle, 3, identity, identity, None
    )
    host = (c.c_double * 2)(1, 2)
    status, handle = scope.register(host, [2])
    scope.check(status)
    device = scope.gpu(handle, access(flags=3))
    device[1] += 10
    scope.gpu_end(handle)
    assert list(host) == [1, 2]
    scope.close()
    assert list(host) == [1, 12]
    lines = capfd.readouterr().err.splitlines()
    evidence = [
        json.loads(line.removeprefix("FORT_SCOPED evidence "))
        for line in lines
        if line.startswith("FORT_SCOPED evidence ")
    ]
    completion = [
        row for row in evidence if row["event"] == "completion_statistics"
    ]
    assert len(completion) == 1
    assert completion[0]["context"] == scope.handle.value
    closes = [line for line in lines if line.startswith("FORT_SCOPED close ")]
    assert len(closes) == 1
    assert f"context={scope.handle.value} " in closes[0]
    assert "procedure=" + identity.decode() in closes[0]


def test_cpp_callback_exception_is_contained_and_cannot_publish_or_replay(
    domain_runtime, tmp_path
):
    source = tmp_path / "throws.cpp"
    source.write_text(r"""
#include "scoped_runtime.h"
#include <cassert>
#include <stdexcept>
int worker(void *,const fort_scope_external_view_v1 *,size_t,void *,int *) {
    throw std::runtime_error("provider exception");
}
int main() {
    fort_scope_t context=0; fort_buffer_t buffer=0;
    assert(!fort_scope_create(0,&context));
    double host[2]={3,5}; size_t extents[1]={2}; int64_t lower[1]={-1};
    fort_scope_layout layout{1,FORT_SCOPE_REAL64,8,host,extents,lower,1};
    assert(!fort_scope_register(context,1,1,&layout,1,&buffer));
    fort_scope_access access{}; access.flags=FORT_SCOPE_READ_ALL|FORT_SCOPE_WRITE_ALL;
    fort_scope_external_binding_v1 binding{buffer,FORT_SCOPE_REAL64,1,8,access};
    fort_scope_external_call_v1 call{1,0,&binding,1,0,0}; fort_scope_external_report_v1 report{};
    assert(fort_scope_external_execute_v1(context,&call,worker,nullptr,&report)==FORT_SCOPE_EXECUTION);
    assert(report.started==1 && !report.committed);
    assert(fort_scope_close(context)==FORT_SCOPE_EXECUTION);
    assert(host[0]==3 && host[1]==5);
}
""")
    target = tmp_path / "throws"
    compiler = shutil.which("g++-14") or shutil.which("g++")
    command = [
        compiler,
        "-std=c++17",
        "-I",
        str(RUNTIME),
        str(source),
        domain_runtime._name,
        "-o",
        str(target),
    ]
    # The already-built runtime is passed as an absolute DT_NEEDED path, so
    # this client does not compile another implementation or select by PATH.
    built = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert built.returncode == 0, built.stderr
    run = subprocess.run(
        [str(target)], capture_output=True, text=True, timeout=10
    )
    assert run.returncode == 0, run.stdout + run.stderr

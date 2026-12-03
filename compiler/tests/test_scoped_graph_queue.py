"""Owned deferred tasks keep virtual definitions separate from executed state."""

# ruff: noqa: F811 - imported pytest fixture.
from __future__ import annotations

import ctypes as c

import pytest

from compiler.tests.test_scoped_access_batch import Binding, pack
from compiler.tests.test_scoped_graph_replay import (  # noqa: F401
    Kernel,
    Task,
    graphs,
    kernel,
)
from compiler.tests.test_scoped_runtime import (  # noqa: F401
    SIZE,
    TOKEN,
    Scope,
    access,
    runtime,
)


class QueueStats(c.Structure):
    _fields_ = [
        (name, c.c_uint32)
        for name in ("version", "queue_enabled", "graphs_enabled", "reserved")
    ] + [
        (name, TOKEN)
        for name in (
            "accepted_tasks",
            "submissions",
            "conflict_flushes",
            "explicit_flushes",
            "pending_tasks",
            "peak_pending_tasks",
            "copied_argument_bytes",
            "direct_submissions",
            "direct_kernels",
            "graph_resource_fallbacks",
        )
    ]


class Member(c.Structure):
    _fields_ = [("bindings", c.POINTER(Binding)), ("binding_count", SIZE)]


@pytest.fixture
def queue(graphs):
    graphs.fort_scope_graph_enqueue_v1.argtypes = [
        TOKEN,
        TOKEN,
        c.POINTER(Task),
        c.POINTER(SIZE),
    ]
    graphs.fort_scope_graph_enqueue_members_v1.argtypes = [
        TOKEN,
        TOKEN,
        c.POINTER(Kernel),
        c.POINTER(SIZE),
        c.POINTER(Member),
        SIZE,
    ]
    graphs.fort_scope_graph_flush_v1.argtypes = (
        graphs.fort_scope_graph_queue_cancel_v1.argtypes
    ) = [TOKEN]
    graphs.fort_scope_graph_queue_stats_get_v1.argtypes = [
        TOKEN,
        c.POINTER(QueueStats),
    ]
    return graphs


def stats(scope):
    out = QueueStats()
    scope.check(
        scope.lib.fort_scope_graph_queue_stats_get_v1(
            scope.handle, c.byref(out)
        )
    )
    assert out.version == 1
    return out


def reserve(scope, identity, *, initialized=False):
    values = (c.c_double * 8)(*range(8))
    status, handle = scope.register(
        values, [8], identity=identity, initialized=initialized
    )
    scope.check(status)
    pointer = c.c_void_p()
    scope.check(
        scope.lib.fort_scope_device_reserve_many_v1(
            scope.handle, c.byref(handle), 1, c.byref(pointer)
        )
    )
    return values, handle


def enqueue(scope, key, bindings, *, scalar=7):
    value = c.c_int(scalar)
    arguments = (c.c_void_p * 1)(c.addressof(value))
    descriptor = kernel()
    descriptor.arguments, descriptor.argument_count = arguments, 1
    task = Task(descriptor, bindings, len(bindings))
    sizes = (SIZE * 1)(c.sizeof(value))
    return scope.lib.fort_scope_graph_enqueue_v1(
        scope.handle, key, c.byref(task), sizes
    )


def enqueue_members(scope, key, *members):
    value = c.c_int(7)
    arguments = (c.c_void_p * 1)(c.addressof(value))
    descriptor = kernel()
    descriptor.arguments, descriptor.argument_count = arguments, 1
    packed = (Member * len(members))(
        *(Member(bindings, len(bindings)) for bindings in members)
    )
    return scope.lib.fort_scope_graph_enqueue_members_v1(
        scope.handle,
        key,
        c.byref(descriptor),
        (SIZE * 1)(c.sizeof(value)),
        packed,
        len(members),
    )


@pytest.mark.native
def test_independent_members_queue_as_one_launch_with_united_effects(queue):
    scope = Scope(queue)
    _, a = reserve(scope, 1)
    _, b = reserve(scope, 2)
    _, shared = reserve(scope, 3, initialized=True)
    host, other = reserve(scope, 4, initialized=True)
    # Two members write different arrays and read different halves of a third.
    scope.check(
        enqueue_members(
            scope,
            11,
            pack((a, access(flags=6)), (shared, access(read=[([0], [4])]))),
            pack((b, access(flags=6)), (shared, access(read=[([4], [8])]))),
        )
    )
    result = stats(scope)
    assert result.accepted_tasks == result.pending_tasks == 1
    assert scope.stats().launches == 0
    # The one queued launch reads both halves: a host write to either half
    # must run it first, which the reference backend cannot do.
    for lower in (1, 6):
        assert (
            queue.fort_scope_host_begin(
                scope.handle,
                shared,
                c.byref(access(write=[([lower], [lower + 1])])),
            )
            == 4
        )
    # Work on an unrelated array leaves it queued, as does reading the shared one.
    scope.cpu_begin(other, access(flags=3))
    host[0] = 5
    scope.cpu_end(other)
    scope.cpu_begin(shared, access(flags=1))
    scope.cpu_end(shared)
    assert stats(scope).pending_tasks == 1
    scope.check(queue.fort_scope_graph_queue_cancel_v1(scope.handle))
    scope.close()


@pytest.mark.native
def test_members_of_one_array_are_judged_on_their_actual_sections(queue):
    scope = Scope(queue)
    _, a = reserve(scope, 1, initialized=True)
    halves = [
        access(write=[([0], [4])], overwrite=[([0], [4])]),
        access(write=[([4], [8])], overwrite=[([4], [8])]),
    ]
    scope.check(
        enqueue_members(scope, 21, pack((a, halves[0])), pack((a, halves[1])))
    )
    assert stats(scope).pending_tasks == 1
    before = bytes(stats(scope))
    # Overlapping writes, and a read of what another member writes, are refused whole.
    overlap = access(write=[([3], [5])], overwrite=[([3], [5])])
    assert (
        enqueue_members(scope, 22, pack((a, halves[0])), pack((a, overlap)))
        == 5
    )
    assert (
        enqueue_members(
            scope,
            23,
            pack((a, halves[0])),
            pack((a, access(read=[([2], [3])]))),
        )
        == 5
    )
    assert bytes(stats(scope)) == before
    # A refused launch leaves no trace in the definitions later work sees.
    scope.check(
        enqueue_members(scope, 24, pack((a, access(read=[([0], [8])]))))
    )
    assert stats(scope).pending_tasks == 2
    # The same lists again are the same launch: what the members come to is remembered, and a list that
    # differs in one member is judged anew.
    scope.check(
        enqueue_members(scope, 21, pack((a, halves[0])), pack((a, halves[1])))
    )
    scope.check(
        enqueue_members(scope, 21, pack((a, halves[0])), pack((a, halves[1])))
    )
    assert stats(scope).pending_tasks == 4
    assert (
        enqueue_members(scope, 21, pack((a, halves[0])), pack((a, overlap)))
        == 5
    )
    assert (
        enqueue_members(scope, 22, pack((a, halves[0])), pack((a, overlap)))
        == 5
    )
    assert stats(scope).pending_tasks == 4
    scope.check(queue.fort_scope_graph_queue_cancel_v1(scope.handle))
    scope.close()


@pytest.mark.native
def test_member_launch_validates_like_a_single_task(queue):
    scope = Scope(queue)
    _, a = reserve(scope, 1)
    _, b = reserve(scope, 2)
    # No members, a repeated buffer inside one member, and an undefined read.
    assert enqueue_members(scope, 31) == 1
    assert (
        enqueue_members(
            scope, 32, pack((a, access(flags=6)), (a, access(flags=1)))
        )
        == 3
    )
    assert (
        enqueue_members(
            scope, 33, pack((a, access(flags=6))), pack((b, access(flags=1)))
        )
        == 7
    )
    assert stats(scope).pending_tasks == stats(scope).accepted_tasks == 0
    scope.close()


@pytest.mark.native
def test_virtual_definitions_span_entries_and_native_independent_work(queue):
    scope = Scope(queue)
    _, a = reserve(scope, 1, initialized=True)
    _, b = reserve(scope, 2)
    _, out = reserve(scope, 3)
    host, x = reserve(scope, 4, initialized=True)
    scope.check(
        enqueue(scope, 101, pack((a, access(flags=1)), (b, access(flags=6))))
    )
    scope.cpu_begin(x, access(flags=3))
    host[0] = 999
    scope.cpu_end(x)
    assert stats(scope).pending_tasks == 1
    scope.check(
        enqueue(scope, 102, pack((b, access(flags=1)), (out, access(flags=6))))
    )
    assert (
        scope.stats().launches
        == scope.stats().uploads
        == scope.stats().downloads
        == 0
    )
    assert stats(scope).accepted_tasks == stats(scope).pending_tasks == 2
    # The reference backend cannot execute CUDA. Failed drain must retain all
    # accepted work and leave physical/semantic execution state uncommitted.
    assert (
        queue.fort_scope_host_begin(scope.handle, out, c.byref(access(flags=1)))
        == 4
    )
    assert stats(scope).pending_tasks == 2
    scope.check(queue.fort_scope_graph_queue_cancel_v1(scope.handle))
    assert (
        queue.fort_scope_host_begin(scope.handle, out, c.byref(access(flags=1)))
        == 7
    )
    scope.close()


@pytest.mark.native
def test_queued_work_sees_what_the_host_defines_beside_it(queue):
    scope = Scope(queue)
    _, a = reserve(scope, 1)
    lower, upper = ([0], [4]), ([4], [8])
    scope.check(
        enqueue(scope, 1, pack((a, access(write=[lower], overwrite=[lower]))))
    )
    # Nothing defines the upper half yet.
    assert enqueue(scope, 2, pack((a, access(flags=1)))) == 7
    # The host defines it while the launch that defines the lower half waits: the two do not meet.
    scope.cpu_begin(a, access(write=[upper], overwrite=[upper]))
    scope.cpu_end(a)
    assert stats(scope).pending_tasks == 1
    scope.check(enqueue(scope, 3, pack((a, access(flags=1)))))
    assert stats(scope).pending_tasks == 2
    # Without the queued definition the lower half holds nothing again.
    scope.check(queue.fort_scope_graph_queue_cancel_v1(scope.handle))
    assert enqueue(scope, 4, pack((a, access(flags=1)))) == 7
    scope.close()


@pytest.mark.native
def test_recycled_values_stay_where_the_device_holds_all_of_them(queue):
    queue.fort_scope_recycle_v1.argtypes = [TOKEN, TOKEN]
    scope = Scope(queue)
    _, whole = reserve(scope, 1)
    _, mirrored = reserve(scope, 2, initialized=True)
    scope.gpu(whole, access(flags=6))
    scope.gpu_end(whole)
    for handle in (whole, mirrored):
        scope.check(queue.fort_scope_recycle_v1(scope.handle, handle))
    # Values the device alone holds stay: the work that defines them again changes no state. Values the host
    # holds are forgotten, as a discard forgets them.
    scope.check(enqueue(scope, 1, pack((whole, access(flags=3)))))
    assert enqueue(scope, 2, pack((mirrored, access(flags=1)))) == 7
    scope.check(queue.fort_scope_graph_queue_cancel_v1(scope.handle))
    scope.close()


@pytest.mark.native
def test_invalid_enqueue_preserves_previously_accepted_tasks(queue):
    scope = Scope(queue)
    _, a = reserve(scope, 1)
    _, b = reserve(scope, 2)
    scope.check(enqueue(scope, 1, pack((a, access(flags=6)))))
    before = bytes(stats(scope))
    assert enqueue(scope, 2, pack((b, access(flags=1)))) == 7
    assert bytes(stats(scope)) == before
    assert enqueue(scope, 3, pack((TOKEN(2**63), access(flags=1)))) == 2
    assert bytes(stats(scope)) == before
    # Failed validation cannot leave its private candidate definitions cached.
    scope.check(
        enqueue(scope, 4, pack((a, access(flags=1)), (b, access(flags=6))))
    )
    assert stats(scope).pending_tasks == 2
    scope.check(queue.fort_scope_graph_queue_cancel_v1(scope.handle))
    assert (
        queue.fort_scope_host_begin(scope.handle, a, c.byref(access(flags=1)))
        == 7
    )
    scope.close()


@pytest.mark.native
def test_deferred_chain_exceeds_old_source_windows_without_executing(queue):
    scope = Scope(queue)
    host, handle = reserve(scope, 1)
    for index in range(100):
        scope.check(
            enqueue(
                scope,
                index + 1,
                pack((handle, access(flags=6 if index == 0 else 3))),
                scalar=index,
            )
        )
    result = stats(scope)
    assert (
        result.accepted_tasks
        == result.pending_tasks
        == result.peak_pending_tasks
        == 100
    )
    assert result.copied_argument_bytes == 100 * c.sizeof(c.c_int)
    assert scope.stats().launches == 0
    scope.check(queue.fort_scope_graph_queue_cancel_v1(scope.handle))
    scope.close()
    assert list(host) == list(range(8))


@pytest.mark.native
def test_context_captures_queue_policies_once(queue, monkeypatch):
    monkeypatch.setenv("FORT_SCOPE_GRAPH_QUEUE", "0")
    monkeypatch.setenv("FORT_SCOPE_CUDA_GRAPHS", "0")
    scope = Scope(queue)
    monkeypatch.setenv("FORT_SCOPE_GRAPH_QUEUE", "1")
    monkeypatch.setenv("FORT_SCOPE_CUDA_GRAPHS", "1")
    result = stats(scope)
    assert result.queue_enabled == result.graphs_enabled == 0
    scope.close()


@pytest.mark.native
def test_enqueue_requires_owned_sizes_and_reserved_storage(queue):
    scope = Scope(queue)
    _, handle = reserve(scope, 1)
    bindings = pack((handle, access(flags=6)))
    value = c.c_int(7)
    arguments = (c.c_void_p * 1)(c.addressof(value))
    descriptor = Kernel(
        1,
        0,
        1,
        (c.c_uint32 * 3)(1, 1, 1),
        (c.c_uint32 * 3)(32, 1, 1),
        0,
        arguments,
        1,
    )
    task = Task(descriptor, bindings, 1)
    assert (
        queue.fort_scope_graph_enqueue_v1(scope.handle, 7, c.byref(task), None)
        == 1
    )
    assert (
        queue.fort_scope_graph_enqueue_v1(
            scope.handle, 7, c.byref(task), (SIZE * 1)(0)
        )
        == 1
    )
    assert stats(scope).pending_tasks == 0
    scope.close()

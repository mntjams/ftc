"""
A host statement that reads or changes data that entries keep on the device
announces it in its **Host access**: a read sees the device's values, and the
device's copy and the kept answer of an **Index check** see a change.
"""

from pathlib import Path
from textwrap import dedent
from typing import NamedTuple

import pytest

from compiler.tests.resident_application_support import (
    ProgramGroup,
    prepare_sources,
)
from compiler.tests.source_paths import RESIDENT

# ``read_f`` is an entry that reads the **Element field** ``points%left``.
# ``add_a`` writes ``va`` through the **Index array** ``xis``: its call makes an
# **Index check** and keeps the answer.
WALLS_SOURCE = RESIDENT / "host_writes/walls.f90"
WALLS = WALLS_SOURCE.read_text()

# Host statements between two calls of an entry.
# Natively ``w(5)`` is 8.0 after statements that set ``points(5)%left`` to 8.
# After ones that set ``xis(5)`` to ``xis(4)``, points 4 and 5 both add to
# ``va(8)``: ``va(8), va(10)`` are 3.0 and 1.0.
HOST_WRITES = dedent("""\
    program host_writes
    use walls
    implicit none
    integer :: k, n
    {declarations}
    n = 1000
    allocate(points(n), xis(n), va(2 * n + 8), w(n))
    xis = [(2 * k, k = 1, n)]
    points = [(point(2 * k, 2 * k + 1), k = 1, n)]
    va = 0
    w = 0
    !$fort enter
    call {entry}()
    {statements}
    call {entry}()
    !$fort leave
    print '(a, 2f8.1)', 'w(4), w(5): ', w(4), w(5)
    print '(a, 2f8.1)', 'va(8), va(10): ', va(8), va(10)
    !$fort close
    end program
    """)

ENTRIES = ("walls::read_f", "walls::add_a")


class HostStatement(NamedTuple):
    """
    Host statements between two calls of an entry, the one of them whose
    **Host access** the test checks, and what the program needs for them.
    """

    # The statements, one to a line.
    statements: str

    # The statement whose **Host access** the test checks.
    change: str

    entry: str = "read_f"
    declarations: str = ""
    module: str | Path = WALLS_SOURCE


def write_single(statement: str, entry: str = "read_f") -> HostStatement:
    """Write a ``HostStatement`` of one statement."""
    return HostStatement(statement, statement, entry)


# Host statements that set ``points(5)%left`` in a routine they call.
REACHING = {
    "call": write_single("call set_field()"),
    "function reference": write_single("k = bump_field()"),
}

# Host statements that set ``points(5)%left`` through the whole field.
FIELD_WRITES = {
    "actual argument": write_single("call set_dummy(points%left)"),
    "where": write_single("where (points%left == 11) points%left = 8"),
    "assignment": write_single(
        "points%left = merge(8, points%left, points%left == 11)"
    ),
}

# Host statements that set ``points(5)%left``, natively 11, by a specifier: a
# status to 0, and a unit number to one that is not 11.
STATUSES = {
    "stat= of allocate": HostStatement(
        "allocate(c(n), stat=points(5)%left)",
        "allocate(c(n), stat=points(5)%left)",
        declarations="real(8), allocatable :: c(:)",
    ),
    "stat= of deallocate": HostStatement(
        dedent("""\
            allocate(c(n))
            deallocate(c, stat=points(5)%left)"""),
        "deallocate(c, stat=points(5)%left)",
        declarations="real(8), allocatable :: c(:)",
    ),
}
SPECIFIERS = {
    **STATUSES,
    "newunit=": write_single("open(newunit=points(5)%left, status='scratch')"),
    "iostat= of close": write_single("close(10, iostat=points(5)%left)"),
    "iostat= of write": write_single("write(*, *, iostat=points(5)%left) n"),
    "number=": write_single("inquire(6, number=points(5)%left)"),
}

# A group of the program that holds what the entries read.
WALL_GROUP = "namelist /grp/ k, xis, points"

# Host statements that set ``points(5)%left`` or ``xis(5)`` by a READ of a
# namelist group, which names neither.
NAMELIST_READS = {
    "field": HostStatement(
        "read(text, nml=grp)",
        "read(text, nml=grp)",
        declarations=dedent(f"""\
            character(24) :: text = '&grp points(5)%left=8 /'
            {WALL_GROUP}"""),
    ),
    "index array": HostStatement(
        "read(text, grp)",
        "read(text, grp)",
        "add_a",
        dedent(f"""\
            character(24) :: text = '&grp xis(5)=8 /'
            {WALL_GROUP}"""),
    ),
}

# The READ stands where ``xis`` names another variable.
HIDDEN_VARIABLE = HostStatement(
    dedent("""\
        block
        character :: xis
        read(text, nml=grp)
        end block"""),
    "read(text, nml=grp)",
    "add_a",
    NAMELIST_READS["index array"].declarations,
)

# A group of an object with points, of which the entries read a field.
ROAD = dedent("""\
    type path
      type(point) :: ends(2)
    end type
    type, extends(path) :: road
      integer :: lanes
    end type
    type(road) :: main
    namelist /grp/ main""")

# Groups of an object with arrays that no entry keeps.
OTHER_ARRAYS = {
    **{
        name: dedent(f"""\
            type path
              integer :: steps(10)
            end type
            {declaration}
            namelist /grp/ main""")
        for name, declaration in {
            "allocatable object": "type(path), allocatable :: main",
            "pointer": "type(path), pointer :: main",
            "array of objects": "type(path) :: main(3)",
        }.items()
    },
    "array of objects by DIMENSION": dedent("""\
        type path
          integer :: steps(10)
        end type
        type(path) :: main
        dimension :: main(3)
        namelist /grp/ main"""),
    "nested object": dedent("""\
        type path
          integer :: steps(10)
        end type
        type road
          type(path) :: path
        end type
        type town
          type(road) :: road
        end type
        type state
          type(town) :: town
        end type
        type land
          type(state) :: state
        end type
        type(land) :: main
        namelist /grp/ main"""),
}

# Transfers of namelist groups with variables that the program cannot name or
# that the sources do not show, and of ``ROAD``.
PUBLISHED_GROUPS = {
    "hidden by BLOCK": HIDDEN_VARIABLE,
    "of module without source": HostStatement(
        dedent("""\
            block
            use unseen, only: grp
            read(10, nml=grp)
            end block"""),
        "read(10, nml=grp)",
        "add_a",
    ),
    **{
        f"array of points, {transfer}": HostStatement(
            f"{transfer}(10, nml=grp)",
            f"{transfer}(10, nml=grp)",
            declarations=ROAD,
        )
        for transfer in ("read", "write")
    },
}

# Transfers of groups with no array that an entry keeps.
OTHER_GROUPS = {
    "private to module": HostStatement(
        dedent("""\
            block
            use groups, only: grp
            read(10, nml=grp)
            end block"""),
        "read(10, nml=grp)",
        "add_a",
        module=WALLS
        + dedent("""\
            module groups
            integer, private :: hidden(3)
            namelist /grp/ hidden
            end module
            """),
    ),
    **{
        f"{name}, {transfer}": HostStatement(
            f"{transfer}(10, nml=grp)",
            f"{transfer}(10, nml=grp)",
            declarations=declarations,
        )
        for name, declarations in OTHER_ARRAYS.items()
        for transfer in ("read", "write")
    },
}

# Host statements that set ``points(5)%left`` through an associate name.
ASSOCIATED_FIELDS = {
    "element": HostStatement(
        dedent("""\
            associate (p => points(5))
            p%left = 8
            end associate"""),
        "p%left = 8",
    ),
    "field": HostStatement(
        dedent("""\
            associate (q => points%left)
            q(5) = 8
            end associate"""),
        "q(5) = 8",
    ),
    "section of a field": HostStatement(
        dedent("""\
            associate (q => points(3:7)%left)
            q(3) = 8
            end associate"""),
        "q(3) = 8",
    ),
    "element of an associate name": HostStatement(
        dedent("""\
            associate (p => points)
            associate (r => p(5))
            r%left = 8
            end associate
            end associate"""),
        "r%left = 8",
    ),
}

# Host statements that set ``xis(5)`` to ``xis(4)`` through an associate name.
ASSOCIATED_INDICES = {
    "array": HostStatement(
        dedent("""\
            associate (q => xis)
            q(5) = q(4)
            end associate"""),
        "q(5) = q(4)",
        "add_a",
    ),
    "section": HostStatement(
        dedent("""\
            associate (q => xis(2:6))
            q(4) = q(3)
            end associate"""),
        "q(4) = q(3)",
        "add_a",
    ),
}

# An associate name that a variable has too: in the construct ``xis`` names
# ``va``.
NAMESAKE = HostStatement(
    dedent("""\
        associate (xis => va)
        xis(1) = 3
        end associate"""),
    "xis(1) = 3",
    "add_a",
)

# Inside the construct ``xis`` names ``va``, not the array that ``q`` is a
# section of.
HIDING = HostStatement(
    dedent("""\
        associate (q => xis(2:6), xis => va)
        q(4) = q(3)
        end associate"""),
    "q(4) = q(3)",
    "add_a",
)

# Host statements that run ``set_xis`` or ``take``, which set ``xis(5)`` to
# ``xis(4)``, through a pointer at a routine or a defined assignment.
UNNAMED_CALLS = {
    "pointer at a routine": HostStatement(
        dedent("""\
            pp => set_xis
            call pp()"""),
        "call pp()",
        "add_a",
        "procedure(set_xis), pointer :: pp => null()",
    ),
    "defined assignment": HostStatement(
        "b = 3", "b = 3", "add_a", "type(box) :: b"
    ),
}

# ``bigbox`` extends ``box``, which ``take`` takes as ``class(box)``.
# ``tbox`` binds ``take_bound`` to ``assignment(=)``.
# Both set ``xis(5)`` to ``xis(4)``.
ASSIGNING = (
    WALLS.replace(
        "type(point), allocatable",
        dedent("""\
            type, extends(box) :: bigbox
              integer :: more = 0
            end type
            type tbox
              integer :: held = 0
            contains
              procedure :: take_bound
              generic :: assignment(=) => take_bound
            end type
            type(point), allocatable"""),
    )
    .replace("type(box), intent(out) :: to", "class(box), intent(inout) :: to")
    .replace(
        "end module",
        dedent("""\
            subroutine take_bound(to, from)
              class(tbox), intent(inout) :: to
              integer, intent(in) :: from
              to%held = from
              xis(5) = xis(4)
            end subroutine
            end module"""),
    )
)

# Defined assignments that the routines of ``ASSIGNING`` run.
ASSIGNMENTS = {
    "bound to the type": HostStatement(
        "tb = 3", "tb = 3", "add_a", "type(tbox) :: tb", ASSIGNING
    ),
    "of an extending type": HostStatement(
        "bb = 3", "bb = 3", "add_a", "type(bigbox) :: bb", ASSIGNING
    ),
}

# The arrays of ``WALLS`` as targets of pointers.
TARGETS = WALLS.replace(
    "type(point), allocatable :: points(:)",
    "type(point), allocatable, target :: points(:)",
).replace(
    "integer, allocatable :: xis(:)", "integer, allocatable, target :: xis(:)"
)

# Host statements that set ``xis(5)`` to ``xis(4)``, or ``points(5)%left`` to
# 8, through a pointer.
POINTER_VARIABLES = {
    "element of an index array": HostStatement(
        dedent("""\
            ip => xis(5)
            ip = xis(4)"""),
        "ip = xis(4)",
        "add_a",
        "integer, pointer :: ip => null()",
        TARGETS,
    ),
    "element of an array of points": HostStatement(
        dedent("""\
            pt => points(5)
            pt%left = 8"""),
        "pt%left = 8",
        "read_f",
        "type(point), pointer :: pt => null()",
        TARGETS,
    ),
    "value of a field": HostStatement(
        dedent("""\
            ip => points(5)%left
            ip = 8"""),
        "ip = 8",
        "read_f",
        "integer, pointer :: ip => null()",
        TARGETS,
    ),
    "array at a field": HostStatement(
        dedent("""\
            fp => points%left
            fp(5) = 8"""),
        "fp(5) = 8",
        "read_f",
        "integer, pointer :: fp(:) => null()",
        TARGETS,
    ),
    "pointer of a namelist group": HostStatement(
        dedent("""\
            xp => xis
            read(text, nml=grp)"""),
        "read(text, nml=grp)",
        "add_a",
        dedent("""\
            integer, pointer :: xp(:) => null()
            character(24) :: text = '&grp xp(5)=8 /'
            namelist /grp/ xp"""),
        TARGETS,
    ),
}

# ``tweak`` sets ``xis(5)`` to ``xis(4)`` through a pointer of its own.
# ``holder`` and ``path`` have pointer components.
# INTENT(IN) lets ``set_target`` change what its pointer points at, and VALUE
# gives ``look`` a copy.
POINTING = TARGETS.replace(
    "type box",
    dedent("""\
        type holder
          integer, pointer :: a(:) => null()
        end type
        type path
          type(point), pointer :: ip(:) => null()
        end type
        type box"""),
).replace(
    "end module",
    dedent("""\
        subroutine tweak()
          integer, pointer :: p(:) => null()
          p => xis
          p(5) = p(4)
        end subroutine
        subroutine nudge(h)
          type(holder), intent(inout) :: h
          h%a(5) = h%a(4)
        end subroutine
        subroutine set_target(p)
          integer, pointer, intent(in) :: p(:)
          p(5) = p(4)
        end subroutine
        subroutine set_value(x)
          integer, intent(inout) :: x
          x = 8
        end subroutine
        subroutine look(x)
          real(8), value :: x
          if (x < 0) print *, x
        end subroutine
        end module"""),
)

POINTERS = {
    **POINTER_VARIABLES,
    "component": HostStatement(
        dedent("""\
            hp%a => xis
            hp%a(5) = hp%a(4)"""),
        "hp%a(5) = hp%a(4)",
        "add_a",
        "type(holder) :: hp",
        POINTING,
    ),
    "component read into": HostStatement(
        dedent("""\
            hp%a => xis
            read(text, *) hp%a(5)"""),
        "read(text, *) hp%a(5)",
        "add_a",
        dedent("""\
            type(holder) :: hp
            character :: text = '8'"""),
        POINTING,
    ),
}

# Writes through pointers that host code cannot name, or cannot ask where they
# point: every value comes back.
UNASKED_POINTERS = {
    "of a called routine": HostStatement(
        "call tweak()", "call tweak()", "add_a", module=POINTING
    ),
    "handed to a called routine": HostStatement(
        dedent("""\
            hp%a => xis
            call nudge(hp)"""),
        "call nudge(hp)",
        "add_a",
        "type(holder) :: hp",
        POINTING,
    ),
    "field of list handed to a called routine": HostStatement(
        dedent("""\
            paths(2)%ip => points
            call set_value(paths(2)%ip(5)%left)"""),
        "call set_value(paths(2)%ip(5)%left)",
        "read_f",
        "type(path) :: paths(3)",
        POINTING,
    ),
    "without status": HostStatement(
        dedent("""\
            up => xis
            up(5) = up(4)"""),
        "up(5) = up(4)",
        "add_a",
        "integer, pointer :: up(:)",
        POINTING,
    ),
}

# Host statements that read ``xis`` through a pointer that host code cannot ask
# where it points.
UNASKED_READS = {
    name: HostStatement(
        dedent(f"""\
            up => xis
            {read}"""),
        read,
        "add_a",
        dedent("""\
            integer, pointer :: up(:)
            character :: text = '8'
            real(8) :: c(30)
            namelist /grp/ up"""),
        TARGETS,
    )
    for name, read in {
        "subscript of input item": "read(text, *) c(up(5))",
        "unit of skipped record": "read(up(5))",
        "namelist group written": "write(*, nml=grp)",
    }.items()
}

# Host statements that change a field of the elements of a **List**.
LIST_CHANGES = {
    name: HostStatement(
        dedent(f"""\
            allocate(roads(2)%ip(5))
            {change}"""),
        change,
        declarations=dedent("""\
            type road
              type(point), allocatable :: ip(:)
            end type
            type(road) :: roads(3)
            character :: text = '8'"""),
    )
    for name, change in {
        "input item": "read(text, *) roads(2)%ip(5)%left",
        "status": "close(10, iostat=roads(2)%ip(5)%left)",
    }.items()
}

# Host statements that read ``va``, which ``add_a`` writes, and do not change
# it.
# These programs print it wrong where the statement discards the values on the
# device, or leaves them there.
PRINTED_READS = {
    "subscript in deallocate": HostStatement(
        dedent("""\
            allocate(hs(1)%a(n))
            deallocate(hs(nint(va(2)))%a)"""),
        "deallocate(hs(nint(va(2)))%a)",
        "add_a",
        "type(holder) :: hs(3)",
        POINTING,
    ),
    "namelist group written": HostStatement(
        "write(*, nml=grp)",
        "write(*, nml=grp)",
        "add_a",
        "namelist /grp/ va",
    ),
}

VALUE_READ = HostStatement(
    "call look(va(2))", "call look(va(2))", "add_a", module=POINTING
)

# Statements other than WRITE and PRINT that read or change what the entries
# keep, if only by a specifier.
TRANSFERS = {
    **{
        name: host
        for name, host in SPECIFIERS.items()
        if name not in STATUSES and name != "iostat= of write"
    },
    **{
        f"namelist group: {name}": host for name, host in NAMELIST_READS.items()
    },
    "subscript of input item": HostStatement(
        "read(text, *) c(nint(va(2)))",
        "read(text, *) c(nint(va(2)))",
        "add_a",
        dedent("""\
            character :: text = '8'
            real(8) :: c(3)"""),
    ),
    "unit of skipped record": HostStatement(
        dedent("""\
            open(10, status='scratch', form='unformatted')
            write(10) n
            rewind(10)
            read(xis(5))"""),
        "read(xis(5))",
        "add_a",
    ),
    "transfer waited for": write_single("wait(6, id=xis(5))", "add_a"),
}

# A host loop that sets ``xis(5)`` to ``xis(4)`` through a pointer **Dummy
# argument** with INTENT(IN).
# The PRINT keeps the loop on the host, which gets one **Host access** for its
# calls too.
POINTER_DUMMY = HostStatement(
    dedent("""\
        do k = 1, 2
          print *, k
          call set_target(xis)
        end do"""),
    "do k = 1, 2",
    "add_a",
    module=POINTING,
)

# A pointer at characters, which no entry keeps.
CHARACTERS = HostStatement(
    dedent('''\
        allocate(cq)
        cq = "abc"'''),
    'cq = "abc"',
    "add_a",
    "character(len=5), pointer :: cq => null()",
)

# Host statements above after which the native output is the one that the
# comment on ``HOST_WRITES`` gives.
# ``SPECIFIERS`` set ``points(5)%left`` to other values.
CHANGES = {
    f"{group}: {name}": host
    for group, hosts in {
        "reaching": REACHING,
        "field": FIELD_WRITES,
        "associate": {**ASSOCIATED_FIELDS, **ASSOCIATED_INDICES},
        "unnamed": {**UNNAMED_CALLS, **ASSIGNMENTS},
        "pointer": {**POINTERS, **UNASKED_POINTERS},
        "namelist": {**NAMELIST_READS, "hidden variable": HIDDEN_VARIABLE},
        "dummy argument": {"pointer": POINTER_DUMMY},
    }.items()
    for name, host in hosts.items()
}

# A function of another module reads an element field that an entry changes,
# under a USE of its own, in a host loop of a selected routine: the PRINT keeps
# the loop on the host.
GASES = RESIDENT / "host_writes/buoyancy/gases.f90"

# Natively each ``w(i)`` is 2 + 3 + 4.
BUOYANT = RESIDENT / "host_writes/buoyancy/buoyant.f90"

BUOYANT_ENTRIES = ("forces::bump", "forces::buoyancy")


# ``shift`` stays on the host: it writes ``lefts`` through the pointer ``lp``.
# The entry ``fill`` reads ``lefts``.
POINTED = RESIDENT / "host_writes/pointed/pointed.f90"

# Natively each call of ``fill`` adds ``lefts(i)`` to ``v(2 * i)``: first
# ``2 * i + 4``, then ``2 * i + 7``.
# The sum is 2000013000000.
SHIFTING = RESIDENT / "host_writes/pointed/shifting.f90"

SHIFTING_ENTRIES = ("walls::shift", "walls::fill")


# ``shift`` is an entry that writes the field ``left`` of the points it is
# handed.
# ``fill`` stays on the host, for a read of ``v`` that the write of another
# iteration may meet: it reads the field by the name of the array.
HANDED = RESIDENT / "host_writes/handed/handed.f90"

# Natively the first call of ``fill`` sets ``v(2 * i)`` to ``2 * i + 5``, and
# the second to ``2 * i + 8``; the other cells keep their numbers.
# The sum is 2000041000136.
HANDING = RESIDENT / "host_writes/handed/handing.f90"

HANDED_ENTRIES = ("walls::shift", "walls::fill")


def write_host_writes(host: HostStatement) -> str:
    """Write the program with the statements of ``host``."""
    return HOST_WRITES.format(
        declarations=host.declarations,
        entry=host.entry,
        statements=host.statements,
    )


SET_XIS = write_single("call set_xis()", "add_a")
HOST_PROGRAMS = {
    host: f"host_writes_{i}"
    for i, host in enumerate(
        (
            *CHANGES.values(),
            *SPECIFIERS.values(),
            *PRINTED_READS.values(),
            SET_XIS,
        )
    )
}
HOST_MODULES = {
    WALLS_SOURCE: "walls",
    ASSIGNING: "assigning",
    TARGETS: "targets",
    POINTING: "pointing",
}
HOST_GROUPS = {
    module: ProgramGroup(
        module,
        ENTRIES,
        {
            name: write_host_writes(host)
            for host, name in HOST_PROGRAMS.items()
            if host.module == module
        },
        original_name="host_writes",
    )
    for module in HOST_MODULES
}


@pytest.mark.parametrize(
    "group", HOST_GROUPS.values(), ids=list(HOST_MODULES.values())
)
def test_grouping_host_writes_preserves_preparation(tmp_path, group):
    group.check_preparation(tmp_path)


def write_taken(name: str) -> str:
    """Write the call that has the host take ``name`` from the domain."""
    return dedent(f"""\
        if (fort_host1) call resident%host_takes([ &
                  resident%held({name})])""")


def write_observed(name: str) -> str:
    """Write the call that brings the host's copy of ``name`` up to date."""
    return dedent(f"""\
        if (fort_host1) call resident%observe([ &
                  resident%held({name})])""")


def prepare_program(tmp_path, module_text, program_text, routines):
    """
    Prepare a module and a program with ``routines`` selected.

    Returns the program as the preparation writes it.
    """
    _, texts = prepare_sources(
        tmp_path,
        {"module.f90": module_text, "program.f90": program_text},
        routines,
    )
    name = (
        program_text.name if isinstance(program_text, Path) else "program.f90"
    )
    return texts[name]


def prepare_host_writes(tmp_path, host: HostStatement) -> str:
    """
    Prepare the program of ``host``, and find what the preparation writes
    right before the statement whose **Host access** the test checks.

    That is all between it and the line before it, without that line.
    """
    text = prepare_program(
        tmp_path, host.module, write_host_writes(host), ENTRIES
    )
    lines = host.statements.splitlines()
    place = lines.index(host.change)
    before = lines[place - 1] if place else f"call {host.entry}()"
    start = text.index(f"\n{before}\n", text.index(f"\ncall {host.entry}()\n"))
    start += len(before) + 1
    return text[start : text.index(f"\n{host.change}\n", start)]


@pytest.mark.parametrize(
    "host",
    [
        *REACHING.values(),
        *FIELD_WRITES.values(),
        *STATUSES.values(),
        SPECIFIERS["iostat= of write"],
    ],
    ids=[*REACHING, *FIELD_WRITES, *STATUSES, "iostat= of write"],
)
def test_change_of_field_takes_its_elements(tmp_path, host):
    access = prepare_host_writes(tmp_path, host)

    # The domain forgets its copy of the field.
    assert "call resident%host_objects(.true., c_loc(points)" in access


@pytest.mark.parametrize(
    "host", PUBLISHED_GROUPS.values(), ids=list(PUBLISHED_GROUPS)
)
def test_namelist_group_that_may_hold_kept_array_publishes(tmp_path, host):
    access = prepare_host_writes(tmp_path, host)
    assert "call resident%publish()" in access


@pytest.mark.parametrize("host", OTHER_GROUPS.values(), ids=list(OTHER_GROUPS))
def test_namelist_group_without_kept_array_gets_no_access(tmp_path, host):
    assert "resident" not in prepare_host_writes(tmp_path, host)


def test_namelist_group_of_object_with_only_character_array_gets_no_access(
    tmp_path,
):
    host = HostStatement(
        "read(10, nml=grp)",
        "read(10, nml=grp)",
        declarations=dedent("""\
            type label
              integer :: size
              character(5) :: lines(2)
            end type
            type(label), allocatable :: title
            namelist /grp/ title"""),
    )
    assert "resident" not in prepare_host_writes(tmp_path, host)


def test_format_in_place_of_namelist_group_gets_no_access(tmp_path):
    host = HostStatement(
        "write(*, form)",
        "write(*, form)",
        declarations=dedent(f"""\
            character(4) :: form = '(a)'
            {WALL_GROUP}"""),
    )
    assert "resident" not in prepare_host_writes(tmp_path, host)


@pytest.mark.parametrize(
    "host",
    [
        *ASSOCIATED_FIELDS.values(),
        *ASSOCIATED_INDICES.values(),
        NAMESAKE,
        HIDING,
    ],
    ids=[*ASSOCIATED_FIELDS, *ASSOCIATED_INDICES, "namesake", "hiding"],
)
def test_change_through_associate_name_publishes(tmp_path, host):
    access = prepare_host_writes(tmp_path, host)
    assert "call resident%publish()" in access


def test_call_through_pointer_at_routine_publishes(tmp_path):
    access = prepare_host_writes(
        tmp_path, UNNAMED_CALLS["pointer at a routine"]
    )

    # The routine cannot be told: every value comes back, and the domain lets
    # go of its copies.
    assert "call resident%publish()" in access


@pytest.mark.parametrize(
    "host",
    [UNNAMED_CALLS["defined assignment"], *ASSIGNMENTS.values()],
    ids=["interface", *ASSIGNMENTS],
)
def test_defined_assignment_takes_what_its_routine_sets(tmp_path, host):
    assert write_taken("xis") in prepare_host_writes(tmp_path, host)


def test_assignment_of_other_type_runs_no_routine(tmp_path):
    # ``take`` assigns an integer to a box, not to a cell of ``va``.
    access = prepare_host_writes(tmp_path, write_single("va(1) = 3", "add_a"))
    assert "xis" not in access


@pytest.mark.parametrize(
    "host",
    [
        *POINTERS.values(),
        *UNASKED_POINTERS.values(),
        *UNASKED_READS.values(),
        POINTER_DUMMY,
    ],
    ids=[*POINTERS, *UNASKED_POINTERS, *UNASKED_READS, "dummy argument"],
)
def test_use_of_pointer_publishes(tmp_path, host):
    access = prepare_host_writes(tmp_path, host)
    assert "resident%publish()" in access
    assert "resident%held" not in access


# No access to one array covers the lists of a table.
@pytest.mark.parametrize("host", LIST_CHANGES.values(), ids=list(LIST_CHANGES))
def test_change_of_list_publishes(tmp_path, host):
    access = prepare_host_writes(tmp_path, host)
    assert "call resident%publish()" in access


@pytest.mark.parametrize(
    ("array", "host"),
    [
        ("va", VALUE_READ),
        ("va", PRINTED_READS["namelist group written"]),
        ("xis", write_single("write(xis(3), *) n", "add_a")),
    ],
    ids=["argument passed by value", "namelist group written", "unit number"],
)
def test_array_that_host_statement_only_reads_is_observed(
    tmp_path, array, host
):
    access = prepare_host_writes(tmp_path, host)
    assert write_observed(array) in access
    assert "host_takes" not in access
    assert "release" not in access


@pytest.mark.parametrize("host", TRANSFERS.values(), ids=list(TRANSFERS))
def test_transfer_that_names_kept_array_publishes(tmp_path, host):
    access = prepare_host_writes(tmp_path, host)
    assert "call resident%publish()" in access
    assert "resident%held" not in access


# The condition reads the values on the device, and where it does not hold, the
# component keeps them.
@pytest.mark.parametrize("conditional", [False, True])
def test_host_takes_component_that_it_deallocates(tmp_path, conditional):
    condition = "if (flow%u(1) > 3) " if conditional else ""
    module = dedent(f"""\
        module flows
        type flow_t
          real(8), allocatable :: u(:)
        end type
        type(flow_t) :: flow
        contains
        subroutine step()
          integer :: i
          do i = 1, size(flow%u)
            flow%u(i) = flow%u(i) + 1
          end do
          {condition}deallocate(flow%u)
        end subroutine
        end module
        """)
    _, texts = prepare_sources(
        tmp_path, {"flows.f90": module}, ("flows::step",)
    )

    before = texts["flows.f90"].partition("deallocate(flow % u)")[0]
    before = before.partition("deallocate(flow%u)")[0]
    before, _, inside = before.rpartition("end do")[2].rpartition(") then\n")
    assert "resident%held(flow%u)" in inside
    assert "call resident%host_takes" in inside
    if conditional:
        assert write_observed("flow%u") in before


# An entry keeps the coefficients of ``pts(k)%ip``, whose memory ``drop`` frees.
# The PRINT keeps the loop that calls it on the host.
LISTS = RESIDENT / "host_writes/lists.f90"


def test_values_come_back_before_loop_that_frees_components(tmp_path):
    _, texts = prepare_sources(
        tmp_path, {LISTS.name: LISTS}, ("lists::scale", "lists::step")
    )
    text = texts[LISTS.name]
    before = text[text.index("call scale(2)") : text.index("do k = 1, 2")]
    assert "call resident%publish()" in before


def test_subscript_of_associated_pointer_is_read(tmp_path):
    # ``va`` is what ``add_a`` writes.
    host = HostStatement(
        "hs(nint(va(2)))%a => xis",
        "hs(nint(va(2)))%a => xis",
        "add_a",
        "type(holder) :: hs(3)",
        POINTING,
    )
    assert "resident%held(va)" in prepare_host_writes(tmp_path, host)


def test_pointer_that_no_assignment_associates_gets_no_access(tmp_path):
    # ``ap`` points at storage of its own: no entry keeps it.
    host = HostStatement(
        dedent("""\
            allocate(ap(10))
            ap(1) = 0"""),
        "ap(1) = 0",
        "add_a",
        "integer, pointer :: ap(:) => null()",
    )
    assert "resident" not in prepare_host_writes(tmp_path, host)


def test_pointer_at_characters_gets_no_access(tmp_path):
    assert "resident" not in prepare_host_writes(tmp_path, CHARACTERS)


def test_host_loop_writing_through_pointer_publishes(tmp_path):
    prepare_program(tmp_path, POINTED, SHIFTING, SHIFTING_ENTRIES)
    text = (tmp_path / "prepared/sources" / POINTED.name).read_text()
    shift = text[text.index("subroutine shift") : text.index("subroutine fill")]
    before = shift[: shift.index("do i = 1, size(lp)")]
    assert "call resident%publish()" in before


def test_host_loop_reading_field_of_handed_array_observes_it(tmp_path):
    prepare_program(tmp_path, HANDED, HANDING, HANDED_ENTRIES)
    text = (tmp_path / "prepared/sources" / HANDED.name).read_text()
    fill = text[text.index("subroutine fill") :]

    # The entry binds the field as its dummy argument's: the loop asks for it
    # by where it stands in the array.
    assert (
        "call resident%observe_field(c_loc(points(lbound(points, 1))%left)"
        in fill[: fill.index("do i = 1, size(points)")]
    )


def test_host_loop_reaching_function_that_reads_field_observes_it(tmp_path):
    prepare_program(tmp_path, GASES, BUOYANT, BUOYANT_ENTRIES)
    text = (tmp_path / "prepared/sources" / GASES.name).read_text()
    buoyancy = text[text.index("subroutine buoyancy") :]

    # The field comes back before the loop, under the name the USE of the block
    # gives its array.
    before = buoyancy[: buoyancy.index("do i = 1, size(w)")]
    assert "use gases, only: fort_gases_species => species\n" in before
    assert (
        "call resident%observe_field(c_loc(fort_gases_species(lbound(fort_gases_species, 1))%eps)"
        in before
    )


CALLBACK = RESIDENT / "host_writes/callback.f90"
CALLBACK_DECLARATIONS = {
    "interface body": dedent("""\
        interface
          subroutine f()
          end subroutine
        end interface"""),
    "external": "external :: f",
    "routine": dedent("""\
        abstract interface
          subroutine iface()
          end subroutine
        end interface
        procedure(iface) :: f"""),
}

# Each call of step receives touch to change its index array.
CALLBACK_MODULE = dedent("""\
    module work
    implicit none
    integer, allocatable :: xis(:)
    real(8), allocatable :: va(:)
    contains
    subroutine touch()
      xis(5) = xis(4)
    end subroutine
    subroutine step(f)
    {declaration}
      integer :: i
      do i = 1, size(xis)
        va(xis(i)) = va(xis(i)) + 1.0d0
      end do
      call f()
    end subroutine
    end module
    """)


@pytest.mark.parametrize(
    "declaration",
    CALLBACK_DECLARATIONS.values(),
    ids=list(CALLBACK_DECLARATIONS),
)
def test_call_through_dummy_argument_takes_index_array(tmp_path, declaration):
    module = CALLBACK_MODULE.format(declaration=declaration)
    result, texts = prepare_sources(
        tmp_path, {"work.f90": module, CALLBACK.name: CALLBACK}, ("work::step",)
    )
    assert "work::touch" in result["followed"]
    assert [
        (finding["routine"], finding["text"], finding["arrays"])
        for finding in result["audit"]
    ] == [
        ("work::step", "CALL f", []),
        ("work::touch", "xis(5) = xis(4)", ["xis"]),
    ]
    text = texts["work.f90"]
    before = text[
        text.index("subroutine touch") : text.index("xis(5) = xis(4)")
    ]
    assert write_taken("xis") in before


@pytest.mark.parametrize(
    ("directive", "gets_access"),
    [("!$fort observe(x)", False), ("! Print.", True)],
)
def test_loop_with_directive_of_application_gets_no_access(
    tmp_path, directive, gets_access
):
    module = dedent(f"""\
        module work
        contains
        subroutine step(x, k)
          integer, intent(inout) :: x(:)
          integer, intent(in) :: k
          integer :: i, trip
          do i = 1, size(x)
            x(i) = x(i) + 1
          end do
          do trip = 1, 2
            select case (k + 1)
            case (2)
              {directive}
              print *, x(1)
            end select
          end do
        end subroutine
        end module
        """)
    _, texts = prepare_sources(
        tmp_path, {"work.f90": module}, ("work::step",), minimum_nests=0
    )
    _, _, below = texts["work.f90"].partition("do i = 1, size(x)")
    ahead, _, _ = below.partition("do trip = 1, 2")
    assert ("resident%observe" in ahead) == gets_access

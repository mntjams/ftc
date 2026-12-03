"""Put calls to compiled resident entries back into the source they came from.

The application has one residency domain, the object ``resident`` of the
runtime's module ``fort_resident_application``, which says whether it is
active. Each compiled entry replaces its source span with a block that binds
the arrays to the domain and calls the entry while the domain is active, and
runs the original statements otherwise, with the access to arrays they
would have as host code. A span the compiler rejected stays native, with that
access, unless the caller supplies its own text; where nothing is known of
what it touches, the domain publishes its device values first. The local names of a generated block start with
``fort``. This module infers no effects and grants no activation: both stay
with the caller.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, NamedTuple

from compiler.scopes.resident_syntax import CONSTRUCT_HEADERS, GENERATED

# What stands in a generated block for the statements it replaces, and for the action of a one-line IF.
ORIGINAL = "@ORIGINAL@"
ACTION = "@ACTION@"
# The names of a block that calls an entry: the entry, whether the device runs the statements, the entry's
# answer, and whether index values name each element once, with the state that answer was found in.
_RUN = GENERATED + "device_run"
_RESIDENT = GENERATED + "resident"
_STATUS = GENERATED + "status"
_DISTINCT = GENERATED + "distinct"
_CHECKED = GENERATED + "checked"
# The names of what a block declares for one parameter or one checked array, before the parameter's name or the
# array's number: a handle, the element that stands for an array that is not there, the lower bounds that go
# with it, whether the array has an element, and the mask of the elements that index values name.
_HANDLE = GENERATED + "handle_"
_NONE = GENERATED + "none_"
_LOW = GENERATED + "low_"
_SOME = GENERATED + "some_"
_SEEN = GENERATED + "seen_"
# The names of a block around host statements: whether the domain is asked, and the subscripts of a table.
_HOST = GENERATED + "host"
_TABLE_AXIS = GENERATED + "t"
# The bits of a byte, for the size of an element of derived type.
_BYTE = 8
# The ways host statements use an array, each of which includes those before it.
_ACCESSES = ("read", "write", "release")
# The kinds of host statements that open a construct: their access goes before it.
_OPENING = frozenset({"group", *CONSTRUCT_HEADERS})
# The file that says which sources were written in place of which.
EDITS_FILE = "source-edits.json"


class _Kind(NamedTuple):
    """How arrays of one type and kind reach the domain."""

    # The method of the domain that binds such an array.
    bind: str
    # One element of such an array, as the block that calls the entry declares it.
    element: str
    # What the domain is told of a field of such a type in the elements of an array of derived type.
    field: str


# A default LOGICAL array is kept as the words it is stored in, and a field of it as INTEGER words.
_KINDS = {
    ("real", 8): _Kind("bind_real64", "real(c_double)", "FORT_SCOPE_REAL64"),
    ("real", 4): _Kind("bind_real32", "real(c_float)", "FORT_SCOPE_REAL32"),
    ("integer", 4): _Kind(
        "bind_integer32", "integer(c_int)", "FORT_SCOPE_INTEGER32"
    ),
    ("logical", 4): _Kind(
        "bind_logical32", "logical(c_int)", "FORT_SCOPE_INTEGER32"
    ),
}


def _identity(path: Path) -> dict[str, str]:
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def _kind_of(binding: Mapping[str, Any], what: str) -> _Kind:
    """How the domain takes a bound array, by its type and kind; ``what`` names it for the error."""
    kind = _KINDS.get((binding["type"], binding["kind"]))
    if kind is None:
        raise ValueError(f"Unsupported resident {what} ABI: " + str(binding))
    return kind


def _distinct_check(
    requirements: Sequence[Mapping[str, Any]], number: int
) -> list[str]:
    """Fortran that clears the ``distinct`` flag unless the subscript tuples of one array name each element once.

    ``requirements`` are all those of the array: its tuples are marked in one
    mask, so an element that two of them name, in any nests, is found too.
    """
    array, rank = requirements[0]["array"], len(requirements[0]["indices"])
    seen = f"{_SEEN}{number}"
    lines = [
        f"allocate({seen}("
        + ",".join(
            f"lbound({array},{axis}):ubound({array},{axis})"
            for axis in range(1, rank + 1)
        )
        + "))",
        f"{seen} = .false.",
    ]
    for requirement in requirements:
        indices = requirement["indices"]
        tuple_text = "[" + ", ".join(indices) + "]"
        lines += requirement["loops"]
        lines += [
            f"if (any({tuple_text} < lbound({array})) .or. any({tuple_text} > ubound({array}))) then",
            f"  {_DISTINCT} = .false.",
            f"else if ({seen}({', '.join(indices)})) then",
            f"  {_DISTINCT} = .false.",
            "else",
            f"  {seen}({', '.join(indices)}) = .true.",
            "endif",
        ]
        lines += ["END DO"] * len(requirement["loops"])
    lines.append(f"deallocate({seen})")
    return ["          " + line for line in lines]


class _StandIns(NamedTuple):
    """The arrays of an entry for which one element of the block's own stands where they are not there."""

    # The resources of the arrays that may not be allocated, and of those that may have no element.
    unallocated: set[str]
    empty: set[str]
    # By resource of either: the name of the entry's parameter for the array.
    names: dict[str, str]


def _stand_ins(
    region: Mapping[str, Any],
    entry: Mapping[str, Any],
    bindings: Mapping[str, Mapping[str, Any]],
    written: Collection[str],
) -> _StandIns:
    """The arrays that the nests only read and that need not be there when the nests run.

    An allocatable array that the nests only read may not be allocated when
    they run: a program that is right reads no element of it then. One
    element stands for the array, so that the entry can be called. The same
    holds of an array without an element that the nests read only under
    conditions, such as a field that the configuration at hand does not
    carry, as long as the entry makes no value of its extents (its
    ``sized``): the stand-in has one element where the array has none.
    """
    readable = [
        parameter
        for parameter in region["parameters"]
        if parameter["rank"]
        and parameter["lower_bound_dimension"] is None
        and parameter["resource"] not in written
        and "part" not in bindings[parameter["resource"]]
        and "element_field"
        not in bindings[parameter["resource"]].get("attributes", ())
        and (
            bindings[parameter["resource"]]["type"],
            bindings[parameter["resource"]]["kind"],
        )
        in _KINDS
    ]
    sized = set(entry.get("sized", ()))
    unallocated = {
        parameter["resource"]
        for parameter in readable
        if "allocatable"
        in bindings[parameter["resource"]].get("attributes", ())
    }
    empty = {
        parameter["resource"]
        for parameter in readable
        if bindings[parameter["resource"]].get("conditional")
        and parameter["name"].lower() not in sized
        and not {"pointer", "optional"}
        & set(bindings[parameter["resource"]].get("attributes", ()))
    }
    return _StandIns(
        unallocated,
        empty,
        {
            parameter["resource"]: parameter["name"]
            for parameter in readable
            if parameter["resource"] in unallocated | empty
        },
    )


class _Named(NamedTuple):
    """How a block names what a parameter stands for."""

    # The variable or the array, as the nests name it; of a field, the array of derived type.
    owner: str
    # The whole name, with the components after the owner.
    name: str
    # Whether it is a field of the elements of an array of derived type, and one that is a vector.
    element: bool
    vector: bool
    # The field in the first element of the array: where the values of a field start.
    first: str


@dataclass
class _Bound:
    """What the block that calls an entry passes for each parameter, and how it binds the arrays."""

    region: Mapping[str, Any]
    bindings: Mapping[str, Mapping[str, Any]]
    written: Collection[str]
    stand_ins: _StandIns
    # By parameter: the actual argument.
    actual: dict[str, str] = field(default_factory=dict)
    # The statements that bind the arrays, and the handles they set: all of them, those of arrays that must
    # still be kept once all are bound, and by resource.
    registration: list[str] = field(default_factory=list)
    handles: list[str] = field(default_factory=list)
    plain: list[str] = field(default_factory=list)
    by_resource: dict[str, str] = field(default_factory=dict)
    # The kinds of fields that the block names.
    kinds: set[str] = field(default_factory=set)
    # The declarations of what stands for arrays that are not there.
    declared_stand_ins: list[str] = field(default_factory=list)
    # What must hold of the arrays whose parts are bound, each asked only when the one before it holds.
    parts_there: list[str] = field(default_factory=list)

    def add(self, parameter: Mapping[str, Any]) -> None:
        """Take one parameter of the entry: say what is passed for it, and bind it if it is an array."""
        binding = self.bindings[parameter["resource"]]
        dimension = parameter["lower_bound_dimension"]
        if "part" in binding:
            self.part(parameter, binding)
            return
        named = self._named(parameter, binding)
        if dimension is not None:
            self.actual[parameter["name"]] = self._lower_bound(
                parameter, named, dimension
            )
        elif parameter["rank"] and named.element:
            self.field(parameter, binding, named)
        elif parameter["rank"]:
            self.array(parameter, binding, named)
        elif binding["type"] == "logical" and binding["kind"] != 1:
            # The entry takes LOGICAL values of the C kind.
            self.actual[parameter["name"]] = f"logical({named.name}, c_bool)"
        else:
            self.actual[parameter["name"]] = named.name

    def _named(
        self, parameter: Mapping[str, Any], binding: Mapping[str, Any]
    ) -> _Named:
        """The array as the nests name it: a USE may have renamed it, and its own name may be another's here.

        A field's array of derived type is all that stands before the field:
        an array, or the list of one element of a table.
        """
        spelled = self.region.get("spelled", {})
        declared = binding["name"]
        element = "element_field" in binding.get("attributes", ())
        cut = (
            (lambda text: text.rsplit("%", 1)[0])
            if element
            else (lambda text: text.split("%", 1)[0])
        )
        root, head = cut(parameter["resource"]), cut(declared)
        owner = spelled.get(root, head)
        if (
            root not in spelled
            and "(" in root
            and root.split("(", 1)[0] in spelled
            and "(" in head
        ):
            # An element that comes as a value, or a list, of an array that has another name here.
            owner = spelled[root.split("(", 1)[0]] + head[head.index("(") :]
        name = owner + declared[len(head) :]
        first = (
            f"{owner}(lbound({owner},1))%{name.rsplit('%', 1)[1]}"
            if element
            else ""
        )
        # A vector field of the elements has its own axis ahead of the elements'.
        return _Named(
            owner, name, element, element and binding["rank"] == 2, first
        )

    def _lower_bound(
        self, parameter: Mapping[str, Any], named: _Named, dimension: int
    ) -> str:
        """The lower bound of a dimension of an array, as the block finds it."""
        if named.vector:
            return (
                f"lbound({named.first},1)"
                if dimension == 1
                else f"lbound({named.owner},1)"
            )
        if parameter["resource"] in self.stand_ins.names:
            return f"{_LOW}{self.stand_ins.names[parameter['resource']]}({dimension})"
        # A field of the elements has the bounds of their array; an array that is a component, its own.
        return f"lbound({named.owner if named.element else named.name},{dimension})"

    def _handle(self, parameter: Mapping[str, Any]) -> str:
        """The handle of a parameter's array, which is passed for the parameter."""
        handle = f"{_HANDLE}{parameter['name']}"
        self.actual[parameter["name"]] = handle
        self.by_resource[parameter["resource"]] = handle
        self.handles.append(handle)
        return handle

    def part(
        self, parameter: Mapping[str, Any], binding: Mapping[str, Any]
    ) -> None:
        """A part of an array: ``array(:, :, subscript)`` with the array's own lower bounds."""
        array, subscript, rank = (
            binding["part"]["array"],
            binding["part"]["subscript"],
            binding["rank"],
        )
        if parameter["lower_bound_dimension"] is not None:
            self.actual[parameter["name"]] = (
                f"lbound({array},{parameter['lower_bound_dimension']})"
            )
            return
        method = _kind_of(binding, "array").bind
        handle = self._handle(parameter)
        self.plain.append(handle)
        section = f"{array}({':,' * rank}{subscript})"
        self.registration.append(
            f"        {handle}=resident%{method}({section}, &\n"
            f"          [{', '.join(f'lbound({array},{axis})' for axis in range(1, rank + 1))}],.true., &\n"
            f"          origin='{self.region['procedure']}::{section.lower().replace(' ', '')}',tolerant=.true.)"
        )
        self.parts_there += (
            [f"allocated({array})"] if binding["part"]["allocatable"] else []
        ) + [
            f"({subscript}) >= lbound({array},{rank + 1}) .and. ({subscript}) <= ubound({array},{rank + 1})"
        ]

    def field(
        self,
        parameter: Mapping[str, Any],
        binding: Mapping[str, Any],
        named: _Named,
    ) -> None:
        """A field of the elements of an array of derived type: bound through the domain's copy of it."""
        handle = self._handle(parameter)
        origin = self.region["procedure"] + "::" + binding["name"]
        kind = _kind_of(binding, "field").field
        self.kinds.add(kind)
        owner = named.owner
        self.registration.append(
            f"        {handle}=resident%bind_field(c_loc({named.first}), &\n"
            f"          int(storage_size({owner})/{_BYTE},c_size_t),size({owner},kind=c_size_t),{kind}, &\n"
            f"          {'.true.' if parameter['resource'] in self.written else '.false.'},origin='{origin}'"
            + (
                f", &\n          extent=size({named.first},kind=c_size_t))"
                if named.vector
                else ")"
            )
        )
        if any("may_be" in item for item in self.bindings.values()):
            # A list may be a part of an array whose field another parameter binds, or the other way
            # round: binding the one makes the domain forget the other.
            self.plain.append(handle)

    def array(
        self,
        parameter: Mapping[str, Any],
        binding: Mapping[str, Any],
        named: _Named,
    ) -> None:
        """An array of a name of its own, or one that an object holds: bound where it stands."""
        handle = self._handle(parameter)
        origin = self.region["procedure"] + "::" + binding["name"]
        kind = _kind_of(binding, "array")
        name, resource = named.name, parameter["resource"]
        bind = (
            f"{handle}=resident%{kind.bind}({name},lbound({name}),.true., &\n"
            f"          origin='{origin}',tolerant=.true.)"
        )
        if resource in self.stand_ins.names:
            rank = binding["rank"]
            none, low = (
                f"{_NONE}{parameter['name']}",
                f"{_LOW}{parameter['name']}",
            )
            value = ".false." if binding["type"] == "logical" else "0"
            self.declared_stand_ins += [
                f"      {kind.element}, save, target :: {none}({','.join('1' * rank)}) = {value}",
                f"      integer :: {low}({rank})",
            ]
            unallocated = resource in self.stand_ins.unallocated
            if unallocated and resource in self.stand_ins.empty:
                some = f"{_SOME}{parameter['name']}"
                self.declared_stand_ins.append(f"      logical :: {some}")
                there = [
                    f"        {some} = allocated({name})",
                    f"        if ({some}) {some} = size({name}) > 0",
                    f"        if ({some}) then",
                ]
            else:
                there = [
                    f"        if (allocated({name})) then"
                    if unallocated
                    else f"        if (size({name}) > 0) then"
                ]
            self.registration += [
                *there,
                f"          {low} = lbound({name})",
                "  " + "        " + bind,
                "        else",
                f"          {low} = 1",
                f"          {handle}=resident%{kind.bind}({none},{low},.true., &\n"
                f"            origin='{origin}',tolerant=.true.)",
                "        endif",
            ]
        else:
            self.registration.append("        " + bind)
        self.plain.append(handle)


def _call_lines(
    region: Mapping[str, Any],
    entry: Mapping[str, Any],
    actual: Mapping[str, str],
) -> list[str]:
    """The call of the entry, with what follows it where the device ran the statements.

    An entry that was compiled for some values of its scalars only (its
    ``conditions``) says whether it was called with others: it declines.
    """
    arguments = ["resident%context", "FORT_SCOPE_GPU"] + [
        actual[name] for name in entry["argument_order"][2:]
    ]
    passed = "          " + ", &\n          ".join(arguments)
    # The statements run on the device; DO variables that are read afterwards get their final values here.
    after = ["        " + line for line in region.get("final_iterators", ())]
    if entry.get("conditions"):
        return [
            f"        {_STATUS} = {_RUN}( &",
            passed + ")",
            f"        {_RESIDENT} = {_STATUS} /= FORT_SCOPE_DECLINED",
            f"        if ({_RESIDENT}) then",
            f"          call resident_require({_STATUS})",
            *("  " + line for line in after),
            "        endif",
        ]
    return [f"        call resident_require({_RUN}( &", passed + "))", *after]


def _residency_conditions(
    region: Mapping[str, Any], active: str, parts_there: Iterable[str]
) -> list[str]:
    """What must hold for the device to run the statements, besides the bindings: each asked while all before hold."""
    structures = region.get("structures", ())
    # An empty array of derived type has no element whose fields could be bound.
    code = [
        f"      {_RESIDENT} = {active}"
        + "".join(
            f" .and. size({item['name']}) > 0"
            for item in structures
            if not item.get("exists")
        )
    ]
    for item in structures:
        # Nor has one that is not there, and one whose elements stand apart is not what a binding takes it for.
        # Each is asked only when the one before it holds.
        if item.get("exists"):
            code += [
                f"      if ({_RESIDENT}) {_RESIDENT} = {item['exists']}({item['name']})",
                f"      if ({_RESIDENT}) {_RESIDENT} = size({item['name']}) > 0",
            ]
        if item.get("apart"):
            code.append(
                f"      if ({_RESIDENT}) {_RESIDENT} = is_contiguous({item['name']})"
            )
    code += [
        f"      if ({_RESIDENT}) {_RESIDENT} = {condition}"
        for condition in parts_there
    ]
    # The entry holds no branch that only the host can run: where the condition of one holds, the original
    # statements run.
    code += [
        f"      if ({_RESIDENT}) {_RESIDENT} = .not. ({condition})"
        for condition in region.get("unless", ())
    ]
    return code


def _checked_values(checks: Sequence[Mapping[str, Any]]) -> list[str]:
    """What the answer of the check depends on besides the index arrays, as expressions the caller can evaluate.

    The loops of a check visit as many tuples as their bounds say, the
    subscripts may read scalars, and a tuple is in range by the bounds of
    the array written: a later call with other values has to check again.
    """
    values: dict[str, None] = {}
    for check in checks:
        values.update((name, None) for name in check.get("values", ()))
        for axis in range(1, len(check["indices"]) + 1):
            values[f"lbound({check['array']}, {axis})"] = None
            values[f"ubound({check['array']}, {axis})"] = None
    return list(values)


class _DistinctBlock(NamedTuple):
    """The check that index values name each element once: what the block declares for it, and its statements."""

    declarations: list[str]
    code: list[str]


def _distinct_block(
    checks: Sequence[Mapping[str, Any]], by_resource: Mapping[str, str]
) -> _DistinctBlock:
    """The check of the arrays that the entry writes through index values, made once per publication.

    The answer holds until host code may have changed an index array: one
    that is bound says when that last was, and with none bound any host
    access may have been it.
    """
    if not checks:
        return _DistinctBlock([], [])
    # One mask per array written through index values, shared by all its subscript tuples.
    checked_arrays: dict[str, list[Mapping[str, Any]]] = {}
    for check in checks:
        checked_arrays.setdefault(check["resource"], []).append(check)
    indices = sorted(
        {
            by_resource[root]
            for check in checks
            for root in check["index_resources"]
            if root in by_resource
        }
    )
    values = _checked_values(checks)
    declarations = [
        f"      logical, save :: {_DISTINCT} = .false.",
        f"      integer(c_int64_t), save :: {_CHECKED}({2 + len(indices) + len(values)}) = -1_c_int64_t",
        *(
            f"      logical, allocatable :: {_SEEN}{number}({','.join(':' * len(group[0]['indices']))})"
            for number, group in enumerate(checked_arrays.values(), 1)
        ),
    ]
    since = (
        "resident%changed([" + ", ".join(indices) + "])"
        if indices
        else "resident%stamp"
    )
    check_key = ", ".join(
        [
            "resident%generation",
            since,
            *indices,
            *(f"int({value}, c_int64_t)" for value in values),
        ]
    )
    code = [
        f"      if ({_RESIDENT}) then",
        f"        if (any({_CHECKED} /= [{check_key}])) then",
    ]
    if indices:
        code.append(
            "          call resident%observe([" + ", ".join(indices) + "])"
        )
    code.append(f"          {_DISTINCT} = .true.")
    for number, group in enumerate(checked_arrays.values(), 1):
        code += _distinct_check(group, number)
    code += [
        f"          {_CHECKED} = [{check_key}]",
        "        endif",
        f"        {_RESIDENT} = {_DISTINCT}",
        "      endif",
    ]
    return _DistinctBlock(declarations, code)


def entry_call_block(
    region: Mapping[str, Any],
    entry: Mapping[str, Any],
    kept: Collection[str] = (),
) -> str:
    """The block that replaces one compiled span; ``@ORIGINAL@`` marks the native statements.

    A field of an array of derived type is bound through the domain's copy of
    it. Where the entry writes through index values, the block first checks,
    once per publication, that the subscript tuples of each such array name
    every element at most once, across all its nests; if they do not, the
    original statements run, with the access they need as host code that
    stays on the host (the region's ``fallback``, as the audit judges it;
    ``kept`` holds the resources entries bind): the arrays they read come up
    to date and those they change are taken by the host, and nothing else
    moves. The same happens where an entry that was compiled for some values of its scalars
    only (its ``conditions``) says that it was called with others, and where
    an array cannot be kept as it is bound here: an array is bound by the
    address of its first element and its extents, so an empty array, a
    strided section and a part of an array that is kept as a whole get no
    handle. The same happens where a condition of the region's ``unless``
    holds: the nests have a branch for it that the entry was made without;
    and where one of its ``runtime_guards`` does not: the nests are not of
    the shape the entry was compiled for (a tile step that is not positive,
    sections whose extents differ).
    One element of the block's own stands for an array that the nests
    only read and that is not there: one that is not allocated, or one
    without an element that the nests name only under conditions
    (``conditional``) and whose extents the entry makes no value of (the
    entry's ``sized``). A resource that stands for a part of an array (its ``part``) is
    bound as ``array(:, :, subscript)`` with the array's own lower bounds,
    where the array is allocated and has that part; where it does not, the
    original statements run.
    """
    bindings = {binding["resource"]: binding for binding in region["resources"]}
    written = set(region.get("written_resources", ()))
    bound = _Bound(
        region, bindings, written, _stand_ins(region, entry, bindings, written)
    )
    for parameter in region["parameters"]:
        bound.add(parameter)
    registration = bound.registration
    if region.get("observed"):
        # The call reads elements of these arrays on the host. Should entries keep one on the device, its
        # values come back first.
        registration.insert(
            0,
            "        call resident%observe(["
            + ", ".join(f"resident%held({name})" for name in region["observed"])
            + "])",
        )
    conditional = bool(entry.get("conditions"))
    call = _call_lines(region, entry, bound.actual)
    distinct = _distinct_block(region.get("injective", ()), bound.by_resource)
    # Where no nest of the entry has an iteration, the original statements have nothing to do either.
    active = "resident%active" + (
        f" .and. ({region['runs']})" if region.get("runs") else ""
    )
    code = [
        "    block",
        "      use, intrinsic :: iso_c_binding",
        "      use fort_scoped_memory, only: "
        + ", ".join(
            [
                "FORT_SCOPE_GPU",
                *(["FORT_SCOPE_DECLINED"] if conditional else []),
                *sorted(bound.kinds),
            ]
        ),
        "      use fort_resident_application, only: resident, resident_require",
        "      use " + entry["fortran_module"] + f", only: {_RUN} => run",
        # Variables of the modules of procedures that the nests call, which have no name here.
        *(
            f"      use {module}, only: {alias} => {name}"
            for module, name, alias in region.get("imports", ())
        ),
        *(
            ["      integer(c_int64_t) :: " + ",".join(bound.handles)]
            if bound.handles
            else []
        ),
        *bound.declared_stand_ins,
        f"      logical :: {_RESIDENT}",
        *([f"      integer(c_int) :: {_STATUS}"] if conditional else []),
        *distinct.declarations,
        *_residency_conditions(region, active, bound.parts_there),
        # Where the shape of the nests is not what the entry was compiled for, the original statements run.
        *(
            f"      if ({_RESIDENT}) {_RESIDENT} = {guard}"
            for guard in region["runtime_guards"]
        ),
        f"      if ({_RESIDENT}) then",
        *registration,
    ]
    if bound.plain:
        # An array that cannot be kept as it is bound here (it is empty, or a strided section) has no
        # handle, and one that shares its memory with another of these arrays is no longer kept once the
        # other is bound: the statements stay with the host.
        code.append(
            f"        {_RESIDENT} = resident%kept(["
            + ", ".join(bound.plain)
            + "])"
        )
    code += [
        "      endif",
        *distinct.code,
        f"      if ({_RESIDENT}) then",
        *call,
        # An entry that declines leaves everything as it was, for the original statements.
        *(
            ["      endif", f"      if (.not. {_RESIDENT}) then"]
            if conditional
            else ["      else"]
        ),
        *_fallback(region.get("fallback"), kept, active),
        ORIGINAL,
        "      endif",
        "    end block",
    ]
    return "\n".join(code) + "\n"


def _fallback(
    code: Mapping[str, Any] | None, bound: Collection[str], active: str
) -> list[str]:
    """What the original statements of an entry need where the device does not run them: what they would need
    as host code that stays on the host (``code``, as the audit judges it; see ``host_access_block``).

    The arrays come before the statements: those they read up to date,
    those they change taken by the host. Where entries run in their calls,
    the stay on the device ends; where what they reach is not all known, or
    is not known at all, every value comes back.
    """
    margin = "        "
    if code is None or "arrays" not in code or code.get("publish"):
        return [f"{margin}if ({active}) call resident%publish()"]
    if code.get("leave"):
        return [f"{margin}if ({active}) call resident%end_epoch()"]
    arrays = [
        item for item in code["arrays"] if may_be_kept(item["resource"], bound)
    ]
    through = code.get("through", ())
    if not arrays and not through:
        return []
    if not _is_precise(code, arrays, bound):
        return [f"{margin}if ({active}) call resident%publish()"]
    return _precise_block(
        arrays, _touched(arrays), through, margin, active, True, bound
    )


def _domain_block(
    margin: str, active: str, action: str, statements: bool
) -> list[str]:
    """A block that has the domain do one thing with all it holds, ahead of the statements if they stand in it."""
    return [
        f"{margin}block",
        f"{margin}  use fort_resident_application, only: resident",
        f"{margin}  if ({active}) call resident%{action}()",
        *([ORIGINAL] if statements else []),
        f"{margin}end block",
    ]


def published_native_block() -> str:
    """A rejected span: publish the domain's device values, then run the original statements."""
    return (
        "\n".join(_domain_block("    ", "resident%active", "publish", True))
        + "\n"
    )


def bound_resources(packages: Iterable[Mapping[str, Any]]) -> set[str]:
    """The resources of the arrays that entries bind, and of those that such an array may be.

    The field of a list (``table(i, j)%points%flux``) is bound as the array
    that the list is when the entry is called, which host code may know by a
    name of its own: the export lists them (``may_be``). A part of an array
    that an entry binds is known to host code as the array.
    """
    found: set[str] = set()
    for package in packages:
        for item in package["entries"]:
            for resource in item["region"]["resources"]:
                if resource.get("rank", 1):
                    found.add(resource["resource"])
                    found.update(resource.get("may_be", ()))
                    if "part" in resource:
                        found.add(resource["part"]["resource"])
    return found


def bound_fields(packages: Iterable[Mapping[str, Any]]) -> set[str]:
    """The fields of elements of arrays of derived type that entries bind, each as ``type%field``."""
    return {
        resource["of"]
        for package in packages
        for item in package["entries"]
        for resource in item["region"]["resources"]
        if "of" in resource
    }


def may_be_kept(resource: str, bound: Collection[str]) -> bool:
    """Whether an array that host code names may be one that entries keep on the device.

    ``bound`` holds the resources entries bind. A dummy argument is known by
    its name only, and the array it is associated with may be bound under any
    other: whether the domain holds it is asked when the statement runs. An
    array of derived type counts when entries bind one of its fields.
    """
    return (
        resource in bound
        or resource.startswith("argument::")
        or _holds_fields(resource, bound)
    )


def _holds_fields(resource: str, bound: Iterable[str]) -> bool:
    """Whether entries bind a field of the array of derived type ``resource``."""
    return any(item.startswith(resource + "%") for item in bound)


class _Touched(NamedTuple):
    """The arrays that host statements touch and entries may keep, by what the statements do with them."""

    # The fields of the elements of arrays of derived type, whatever is done with them.
    fields: list[Mapping[str, Any]]
    # The other arrays that are only read, that may change, and that are deallocated.
    read: list[Mapping[str, Any]]
    write: list[Mapping[str, Any]]
    release: list[Mapping[str, Any]]


def _holds_lists(resource: str, bound: Iterable[str]) -> bool:
    """Whether entries may keep arrays that the elements of the array of derived type ``resource`` hold: a list
    of an element (``table(i)%points``) stands apart from the elements, where no span of them covers it."""
    return any(
        item.startswith(resource + "%") and "%" in item[len(resource) + 1 :]
        for item in bound
    )


def _is_precise(
    code: Mapping[str, Any],
    arrays: Sequence[Mapping[str, Any]],
    bound: Collection[str],
) -> bool:
    """Whether each array can be given the access it needs by itself.

    So can every array but where what the statements reach is not all known
    (``publish``), and an array of derived type whose elements hold arrays
    that entries may keep: those stand apart from the elements.
    """
    return not code.get("publish") and not any(
        _holds_lists(item["resource"], bound)
        for item in arrays
        if not item["field"]
    )


def _derived(item: Mapping[str, Any]) -> bool:
    """Whether an array is of derived type."""
    return re.match(r"(?i)\s*(type|class)\s*\(", str(item["type"])) is not None


def _objects_taken(
    margin: str, condition: str, objects: str, writing: bool, spanned: bool
) -> list[str]:
    """Bring back what the domain keeps of the fields of the elements of an array of derived type where
    ``condition`` holds, and with ``writing`` forget it: with ``spanned``, the copies of the fields that stand
    in its elements, where they stand one after the other; otherwise every copy. Only an array the elements of
    which entries bind fields of is a target that the span can be asked of.
    """
    flag = ".true." if writing else ".false."
    if not spanned:
        return [f"{margin}if ({condition}) call resident%host_objects({flag})"]
    return [
        f"{margin}if ({condition}) then",
        f"{margin}  if (is_contiguous({objects})) then",
        f"{margin}    if (size({objects}) > 0) call resident%host_objects({flag}, c_loc({objects}), &",
        f"{margin}      int(size({objects},kind=c_size_t)*(storage_size({objects})/{_BYTE}),c_size_t))",
        f"{margin}  else",
        f"{margin}    call resident%host_objects({flag})",
        f"{margin}  end if",
        f"{margin}end if",
    ]


def _precise_block(
    arrays: Sequence[Mapping[str, Any]],
    touched: _Touched,
    through: Sequence[Mapping[str, Any]],
    margin: str,
    active: str,
    opening: bool,
    bound: Collection[str] = (),
) -> list[str]:
    """A block that gives each array the access it needs before the statements: brought up to date, taken by the
    host, or released.

    The block asks the domain which of the arrays it holds when the
    statements run. An array that is not allocated, associated or present
    has nothing on the device and cannot be bound. Whether it exists is
    asked once, before the statements, which may allocate it. Arrays that may
    change are taken: their values come up to date on the host, and their
    device copies are outdated from then on. Nothing is held while the
    statements run, so nothing needs to be handed back after them: not where
    control leaves them early, not after the opening statement of a
    construct, and not where procedures they call ask for the arrays in turn.
    Of an array of derived type, and of a field of its elements that is
    changed or is a vector, the domain's copies of the fields that stand in
    its elements come back, and with a change they are forgotten. ``bound``
    holds the resources entries bind.
    """
    maybe = [item for item in arrays if item.get("exists")]
    flags = {
        id(item): f"{_HOST}{number}" for number, item in enumerate(maybe, 1)
    }

    def flag(item: Mapping[str, Any]) -> str:
        """The variable that says whether the domain is asked about an array."""
        return flags[id(item)] if item.get("exists") else _HOST

    def handles(items: Iterable[Mapping[str, Any]]) -> str:
        # Asked of the domain, not registered: an array no entry has used yet has nothing on the device.
        return ", &\n".join(
            f"{margin}      resident%held({item['name']})" for item in items
        )

    def calls(action: str, items: Sequence[Mapping[str, Any]]) -> list[str]:
        """One call for the arrays that always exist, and one each for those that may not."""
        groups = [
            [item for item in items if not item.get("exists")],
            *([item] for item in items if item.get("exists")),
        ]
        return [
            f"{margin}  if ({flag(group[0])}) call resident%{action}([ &\n{handles(group)}])"
            for group in groups
            if group
        ]

    def there(item: Mapping[str, Any]) -> list[str]:
        """Whether an array that may not be there is: each inquiry asked only where the one before holds, whether
        it is present first."""
        first, *rest = sorted(
            item["exists"], key=lambda inquiry: inquiry != "present"
        )
        owner = item.get("object", item["name"])
        return [
            f"{margin}  {flag(item)} = {first}({owner})",
            *(
                f"{margin}  if ({flag(item)}) {flag(item)} = {inquiry}({owner})"
                for inquiry in rest
            ),
        ]

    fields = touched.fields
    # A field read of a rank-one array comes back by itself; any other field, and an array of derived type as a
    # whole, by the elements it stands in.
    observed = [
        item
        for item in fields
        if item["access"] == "read" and item["rank"] == 1
    ]
    objects = [item for item in fields if item not in observed] + [
        item
        for item in (*touched.read, *touched.write, *touched.release)
        if _derived(item)
    ]
    read, write, release = (
        [item for item in items if not _derived(item)]
        for items in (touched.read, touched.write, touched.release)
    )
    body = [
        f"{margin}block",
        *(
            [
                f"{margin}  use, intrinsic :: iso_c_binding, only: c_loc"
                + (", c_size_t" if objects else "")
            ]
            if through or fields or objects
            else []
        ),
        f"{margin}  use fort_resident_application, only: resident",
        # Module arrays that host procedures called from here use, under names of their own.
        *(
            f"{margin}  use {item['use'][0]}, only: {item['name'].split('%', 1)[0]} => {item['use'][1]}"
            for item in arrays
            if item.get("use")
        ),
        f"{margin}  logical :: {', '.join([_HOST, *flags.values()])}",
        *(
            [
                f"{margin}  integer :: "
                + ", ".join(
                    f"{_TABLE_AXIS}{axis}"
                    for axis in range(
                        1, max(item["rank"] for item in through) + 1
                    )
                )
            ]
            if through
            else []
        ),
        f"{margin}  {_HOST} = {active}",
        *(line for item in maybe for line in there(item)),
        *(
            f"{margin}  {flag(item)} = {flag(item)} .and. {_HOST}"
            for item in maybe
        ),
    ]
    # RELEASE takes the arrays themselves; the other two take their handles.
    body += [
        f"{margin}  if ({flag(item)}) call resident%release({item['name']})"
        for item in release
    ]
    body += calls("observe", read) + calls("host_takes", write)
    for item in observed:
        body += _field_observed(
            margin + "  ",
            flag(item),
            item["object"],
            item["name"][len(item["object"]) + 1 :],
        )
    for item in objects:
        body += _objects_taken(
            margin + "  ",
            flag(item),
            item.get("object", item["name"]),
            item["access"] != "read",
            item["field"] or _holds_fields(item["resource"], bound),
        )
    body += _lists_observed(through, margin + "  ")
    body += [] if opening else [ORIGINAL]
    body += [f"{margin}end block"]
    return body


def _touched(arrays: Iterable[Mapping[str, Any]]) -> _Touched:
    """The arrays by what statements do with them (see ``_Touched``)."""
    arrays = list(arrays)
    return _Touched(
        [item for item in arrays if item["field"]],
        *(
            [
                item
                for item in arrays
                if item["access"] == mode and not item["field"]
            ]
            for mode in _ACCESSES
        ),
    )


def _inside_condition(condition: str, body: Iterable[str]) -> list[str]:
    """A block in the condition of a one-line IF, around its action in place of the statement."""
    return [
        f"    if ({condition}) then",
        *[line.replace(ORIGINAL, ACTION) for line in body],
        "    end if",
    ]


def host_access_block(
    code: Mapping[str, Any], bound: Collection[str]
) -> str | None:
    """The block around host statements that touch arrays entries keep on the device.

    ``code`` describes the statements as the export does: their ``arrays``
    with how each is used, their ``kind``, whether control ``leaves`` from
    inside, a ``runs`` condition of a loop, and for a one-line IF its
    ``condition`` and ``action``. ``bound`` holds the resources entries bind;
    other arrays need nothing. Arrays that are only read are brought up to
    date and stay on the device; arrays that may change are taken by the
    host before the statements; a deallocated array is released first (see
    ``_precise_block``). Returns None when no array is bound, and a block
    that publishes everything where what the statements reach is not all
    known, or where an array of derived type holds lists that entries may
    keep (see ``_is_precise``). The block asks the domain which of the
    arrays it holds when the statements run, so an array that is empty, or
    that no entry has used yet, costs nothing. ``@ORIGINAL@`` marks the
    statements.
    """
    arrays = [
        item
        for item in code.get("arrays", ())
        if may_be_kept(item["resource"], bound)
    ]
    if "arrays" not in code:
        return published_native_block()
    through = code.get("through", ())
    if (
        not arrays
        and not through
        and not code.get("leave")
        and not code.get("publish")
    ):
        return None
    condition = code.get("condition")
    # The access of a one-line IF belongs to its action where the condition reads none of the arrays: a
    # condition that is rarely true must not bring arrays back, nor end the stay on the device.
    inner = condition is not None and not {
        item["name"].split("%", 1)[0].lower() for item in arrays
    } & set(code["condition_names"])
    margin = "      " if inner else "    "
    # A loop that has no iteration needs nothing.
    active = "resident%active" + (
        f" .and. ({code['runs']})" if code.get("runs") else ""
    )
    if code.get("leave"):
        # Entries run somewhere inside these statements, beside host code that uses the same arrays: no
        # hand-over of arrays covers that. The values come back and stay until the application enters again.
        body = _domain_block(margin, active, "end_epoch", False)
        return (
            "\n".join(
                _inside_condition(condition, [*body, ORIGINAL])
                if inner
                else body
            )
            + "\n"
        )
    # The opening statements of a construct take their access before the construct.
    opening = code.get("kind") in _OPENING
    if _is_precise(code, arrays, bound):
        body = _precise_block(
            arrays, _touched(arrays), through, margin, active, opening, bound
        )
    else:
        body = _domain_block(margin, active, "publish", not opening)
    return (
        "\n".join(_inside_condition(condition, body) if inner else body) + "\n"
    )


def _field_observed(
    margin: str, condition: str, objects: str, member: str
) -> list[str]:
    """Bring a field of the elements of an array of derived type up to date where ``condition`` holds."""
    return [
        f"{margin}if ({condition}) then",
        f"{margin}  if (size({objects}) > 0) call resident%observe_field("
        f"c_loc({objects}(lbound({objects}, 1))%{member}), size({objects}))",
        f"{margin}end if",
    ]


def _lists_observed(
    through: Iterable[Mapping[str, Any]], margin: str
) -> list[str]:
    """Bring up to date the fields that statements read through the lists of a table (``through_tables``).

    Every list of the table is asked: which of them the statements read is
    theirs to decide. The domain knows a field by where its values stand,
    under whatever name an entry bound it.
    """
    lines: list[str] = []
    for item in through:
        axes = [f"{_TABLE_AXIS}{axis}" for axis in range(1, item["rank"] + 1)]
        one = f"{item['table']}({', '.join(axes)})%{item['component']}"
        lines += [
            f"{margin}if ({_HOST}) then",
            *(
                f"{margin}do {name} = lbound({item['table']}, {axis}), ubound({item['table']}, {axis})"
                for axis, name in reversed(list(enumerate(axes, 1)))
            ),
            *_field_observed(
                margin + "  ", f"{item['exists']}({one})", one, item["field"]
            ),
            *(f"{margin}end do" for _name in axes),
            f"{margin}end if",
        ]
    return lines


def _on_shared_lines(
    statements: Iterable[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Host statements that stand on the same source lines as one: their block goes around those lines once.

    The statements that open the parts of a construct (``opens``) stand on
    the lines of the first of them only: the block goes before the construct.
    """
    merged: list[Mapping[str, Any]] = []
    for statement in sorted(
        statements,
        key=lambda item: (
            item["source"],
            item["first_line"],
            item["last_line"],
        ),
    ):
        last = merged[-1] if merged else None
        if (
            last is None
            or last["source"] != statement["source"]
            or statement["first_line"] > last.get("opens", last["last_line"])
        ):
            merged.append(statement)
            continue
        both: dict[str, Any] = {
            **last,
            "last_line": max(last["last_line"], statement["last_line"]),
            # A statement that opens a construct still cannot have anything handed back after it.
            "kind": next(
                (
                    item["kind"]
                    for item in (last, statement)
                    if item.get("kind") in _OPENING
                ),
                "statements",
            ),
            "leaves": bool(last.get("leaves") or statement.get("leaves")),
            "leave": bool(last.get("leave") or statement.get("leave")),
            "publish": bool(last.get("publish") or statement.get("publish")),
        }
        for key in (
            "condition",
            "action",
            "condition_names",
            "runs",
            "arrays",
            "opens",
        ):
            both.pop(key, None)
        if both["kind"] in _OPENING:
            both["opens"] = min(
                item.get("opens", item["last_line"])
                for item in (last, statement)
            )
        if "arrays" in last and "arrays" in statement:
            arrays: dict[str, Mapping[str, Any]] = {}
            for item in (*last["arrays"], *statement["arrays"]):
                known = arrays.get(item["resource"])
                if known is None or _ACCESSES.index(
                    item["access"]
                ) > _ACCESSES.index(known["access"]):
                    arrays[item["resource"]] = item
            both["arrays"] = [arrays[resource] for resource in sorted(arrays)]
        # The fields that each of them reaches through the lists of a table.
        through = {
            (item["table"], item["component"], item["field"]): item
            for item in (
                *last.get("through", ()),
                *statement.get("through", ()),
            )
        }
        if through:
            both["through"] = list(through.values())
        merged[-1] = both
    return merged


class _Edit(NamedTuple):
    """Lines of a source and what goes in their place."""

    first_line: int
    last_line: int
    # The text, in which ``ORIGINAL`` stands for the lines themselves and ``ACTION`` for the action of an IF.
    code: str
    # The rejected region for which the caller may supply the whole text.
    rejected: dict[str, Any] | None
    action: str | None


def _has_statements(block: str) -> bool:
    """Whether a block holds the statements it is generated for; one that does not goes in front of them."""
    return ORIGINAL in block or ACTION in block


def _edits(
    packages: Sequence[Mapping[str, Any]],
    host: Iterable[Mapping[str, Any]],
    natives: bool,
    kept: Collection[str],
) -> dict[str, list[_Edit]]:
    """The edits of each source: around host statements, in place of compiled spans, and around rejected ones.

    With ``natives``, a rejected span is listed even where it needs nothing:
    the caller may have a text of its own for it.
    """
    edits: dict[str, list[_Edit]] = {}
    bound = bound_resources(packages) | set(kept)
    texts: dict[str, list[str]] = {}
    for statement in _on_shared_lines(host):
        if "action" in statement:
            lines = texts.setdefault(
                statement["source"],
                Path(statement["source"]).read_text().splitlines(),
            )
            if not _alone(
                lines[statement["first_line"] - 1 : statement["last_line"]]
            ):
                # The access cannot go inside the condition: the lines that would be written anew hold more.
                statement = {
                    key: value
                    for key, value in statement.items()
                    if key not in {"condition", "action", "condition_names"}
                }
        block = host_access_block(statement, bound)
        if block is not None:
            last = (
                statement["last_line"]
                if _has_statements(block)
                else statement["first_line"] - 1
            )
            edits.setdefault(statement["source"], []).append(
                _Edit(
                    statement["first_line"],
                    last,
                    block,
                    None,
                    statement.get("action"),
                )
            )
    for package in packages:
        for item in package["entries"]:
            region = item["region"]
            edits.setdefault(region["source"], []).append(
                _Edit(
                    region["first_line"],
                    region["last_line"],
                    entry_call_block(region, item["entry"], bound),
                    None,
                    None,
                )
            )
        for region in package["rejected"]:
            block = host_access_block(region, bound)
            if block is not None and not _has_statements(block):
                block += ORIGINAL + "\n"
            if block is not None or natives:
                edits.setdefault(region["source"], []).append(
                    _Edit(
                        region["first_line"],
                        region["last_line"],
                        block or ORIGINAL + "\n",
                        region,
                        region.get("action"),
                    )
                )
    return edits


# A character literal, and the code of a line before its comment.
_LITERAL = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")
_LABEL = re.compile(r"\s*\d")


def _alone(lines: Sequence[str]) -> bool:
    """Whether source lines hold one statement, without a label: another statement or a label would be lost."""
    code = " ".join(_LITERAL.sub("''", line).split("!", 1)[0] for line in lines)
    return ";" not in code and not _LABEL.match(code)


def splice_resident_entries(
    packages: Sequence[Mapping[str, Any]],
    directory: Path,
    *,
    native: Callable[[dict[str, Any], str], str | None] | None = None,
    host: Iterable[Mapping[str, Any]] = (),
    kept: Collection[str] = (),
) -> dict[str, Any]:
    """Write each source with its compiled spans replaced by entry calls.

    ``packages`` are records from ``compile_resident_entries``. A rejected span
    gets the host access its arrays need (see ``host_access_block``), also in
    a procedure where no span compiled: its arrays may be ones that entries
    of other procedures keep on the device. ``native(region,
    original)`` may return the complete replacement for a rejected span, or
    None for the default. ``host`` lists host statements, as
    the export records them, that get the same access around them; those that
    share source lines get it together. ``kept`` names arrays that entries
    may keep under other names than the ones they bind, besides dummies (see
    ``may_be_kept``). Sources are checked against the hashes the export
    recorded. Writes and returns ``source-edits.json``.
    """
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    edits = _edits(packages, host, native is not None, kept)
    expected: dict[str, str] = {}
    for package in packages:
        expected.update(package["source_inputs"])
    records: list[dict[str, Any]] = []
    for source, replacements in edits.items():
        path = Path(source)
        if _identity(path)["sha256"] != expected[source]:
            raise ValueError("Resident numerical source changed: " + source)
        lines = path.read_text().splitlines(keepends=True)
        replacements.sort(
            key=lambda edit: (edit.first_line, edit.last_line, edit.code)
        )
        if any(
            a.last_line >= b.first_line
            for a, b in zip(replacements, replacements[1:], strict=False)
        ):
            raise ValueError("Overlapping resident source replacements")
        for first, last, code, rejected, action in reversed(replacements):
            original = "".join(lines[first - 1 : last])
            custom = (
                native(rejected, original)
                if rejected is not None and native is not None
                else None
            )
            if action is not None:
                code = code.replace(ACTION, "      " + action)
            lines[first - 1 : last] = [
                custom
                if custom is not None
                else code.replace(ORIGINAL, original.rstrip())
            ]
        target = directory / path.name
        if target.exists():
            # Each source is written under its own name: a second of the name would take the first one's place.
            raise ValueError(
                "Two spliced sources share the name "
                + path.name
                + ": "
                + source
            )
        target.write_text("".join(lines))
        records.append(
            {
                "original": _identity(path),
                "replacement": _identity(target),
                "region_count": len(replacements),
            }
        )
    result = {"version": 1, "kind": "resident_source_edits", "sources": records}
    (directory / EDITS_FILE).write_text(json.dumps(result, indent=2) + "\n")
    return result

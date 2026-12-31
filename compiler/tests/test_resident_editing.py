"""
The helpers that the source-to-source passes share: edits of lines, text of a
line, and the model of a loop.
"""

from textwrap import dedent

import pytest
from fparser.two.utils import walk

from compiler.frontend.syntax import (
    find_index_of,
    find_parent_begun_by,
    find_parent_of_kind,
    find_parent_past,
    find_statement_of,
    get_parent,
    is_inside,
    kind_of,
    parse_fortran_once,
    walk_ancestors,
    walk_parent_pairs,
    widen_to_one_line_if,
)
from compiler.resident.array_statements import _allocates
from compiler.resident.cache_forms import _has_value
from compiler.source_analysis.editing import (
    Code,
    Edit,
    Numbered,
    apply_edits,
    change_outside_literals,
    compile_name_pattern,
    find_called_before,
    find_closing_parenthesis,
    find_free_name,
    find_top_level_parts,
    make_margin,
    read_code,
    read_comment,
    read_indent,
    rename_in_lines,
    separate_statements,
    shares_lines,
)
from compiler.source_analysis.routines import (
    LOOP,
    Loop,
    collapse_blanks,
    declare,
    find_local_candidate,
    list_routines,
    read_declarations,
    read_separate_attributes,
)
from compiler.source_analysis.syntax_queries import write_text_of

SOURCE = dedent("""\
    module m
    contains
      subroutine s(a, n)
        integer :: n, i, j
        real :: a(n, n)
        do j = 1, n
          do i = n, 1, -1
            if (a(i, j) > 0) a(i, j) = 0
          end do
        end do
        do while (n > 0)
          n = n - 1
        end do
      end subroutine
    end module
    """)


def test_edits_of_one_place_are_applied_in_order_they_were_made():
    lines = ["a\n", "b\n", "c\n"]
    edits = [
        Edit.insert_before(2, ["first\n"]),
        Edit.insert_after(1, ["second\n"]),
        Edit(3, 3, ["C\n"]),
    ]
    assert apply_edits(list(lines), edits) == [
        "a\n",
        "second\n",
        "first\n",
        "b\n",
        "C\n",
    ]

    # Both put lines in at one place; those put in after a line belong to it.
    before, after = Edit.insert_before(2, []), Edit.insert_after(1, [])
    assert (before.first, before.last) == (after.first, after.last) == (2, 1)
    assert (before.belongs_before, after.belongs_before) == (False, True)


def test_edits_of_one_span_can_be_ordered_by_their_text():
    edits = [Edit.insert_before(1, ["x\n"]), Edit.insert_before(1, ["y\n"])]
    assert apply_edits(["a\n"], edits) == ["y\n", "x\n", "a\n"]
    assert apply_edits(["a\n"], edits, ties_by_text=True) == [
        "x\n",
        "y\n",
        "a\n",
    ]


def test_edits_that_would_lose_one_another_are_refused():
    # Two edits of one line, or lines put in among those an edit replaces: the
    # one applied first would be lost.
    for edits in (
        [Edit(1, 1, ["x\n"]), Edit(1, 1, ["y\n"])],
        [Edit(1, 2, ["x\n"]), Edit(2, 3, ["y\n"])],
        [Edit(1, 3, ["x\n"]), Edit.insert_before(2, ["y\n"])],
    ):
        with pytest.raises(ValueError, match="replace"):
            apply_edits(["a\n", "b\n", "c\n"], edits)

    # Before and after the lines an edit replaces is no place among them.
    edits = [
        Edit(2, 2, ["B\n"]),
        Edit.insert_before(2, ["before\n"]),
        Edit.insert_after(2, ["after\n"]),
    ]
    assert apply_edits(["a\n", "b\n", "c\n"], edits) == [
        "a\n",
        "before\n",
        "B\n",
        "after\n",
        "c\n",
    ]


def test_statements_that_share_line_are_put_on_lines_of_their_own():
    text = dedent("""\
          a = 1; b = 'x;y'   ! c; d
          s = 'ab&
          &c;d'; e = 1
        10 f = 2;
          ! g = 1; h = 2
          t = 'don''t; stop'
        """)
    assert separate_statements(text) == dedent("""\
          a = 1
          b = 'x;y'   ! c; d
          s = 'ab&
          &c;d'
          e = 1
        10 f = 2
          ! g = 1; h = 2
          t = 'don''t; stop'
        """)
    assert [shares_lines([line]) for line in text.splitlines()] == [
        True,
        False,
        True,
        True,
        False,
        False,
    ]

    # A character constant that goes on in the next line holds its semicolons
    # there too.
    assert not shares_lines(["  s = 'ab&\n", "  &c;d'\n"])

    assert separate_statements(
        separate_statements(text)
    ) == separate_statements(text)


def test_line_is_code_and_comment_and_names_are_whole():
    line = "    x = 'a ! b' // y%x  ! x here\n"
    assert (read_indent(line), make_margin(line)) == ("    ", "      ")
    assert read_code(line) == "    x = 'a ! b' // y%x  "
    assert read_comment(line) == "! x here"
    assert [
        match.start()
        for match in compile_name_pattern("x").finditer(read_code(line))
    ] == [4]
    assert compile_name_pattern(["ab", "a"], r"\s*\(").findall(
        "A (1) + ab(2) + abc(3) + b%a(4)"
    ) == ["A (", "ab("]
    assert change_outside_literals([line], str.upper) == [
        "    X = 'a ! b' // Y%X  ! x here\n"
    ]


def test_parentheses_and_parts_between_separators():
    text = "f(a(1, 2), [3, 4]), g(5)"
    assert find_closing_parenthesis(text, 1) == 17
    assert find_closing_parenthesis("(a", 0) is None
    assert [
        text[first:last] for first, last in find_top_level_parts(text, ",")
    ] == [
        "f(a(1, 2), [3, 4])",
        " g(5)",
    ]
    assert find_called_before("size( x", 6) == "size"
    assert find_called_before("a + x", 4) is None


def test_component_after_line_end_keeps_its_name():
    lines = ["x = a % & ! x\n", "\n", "  x + a%x + x\n"]
    assert rename_in_lines(lines, {"x": "y"}) == [
        "y = a % & ! x\n",
        "\n",
        "  x + a%x + y\n",
    ]

    # The continuing line may open with an ``&`` too.
    lines = ["x = a % &\n", "  & x + x\n"]
    assert rename_in_lines(lines, {"x": "y"}) == [
        "y = a % &\n",
        "  & x + y\n",
    ]


def test_character_constant_may_go_on_over_lines():
    lines = [
        "x = 'it''s x & \n",
        "  ! x isn't here\n",
        "\n",
        "  &x' // x ! x's\n",
        "x = x\n",
    ]
    assert rename_in_lines(lines, {"x": "y"}) == [
        "y = 'it''s x & \n",
        *lines[1:3],
        "  &x' // y ! x's\n",
        "y = y\n",
    ]

    code = Code(lines)
    masked = code.masked.split("\n")
    assert [line.strip() for line in masked] == ["x =", "", "", "// x", "x = x"]
    assert code.write_lines() == lines

    # No lines stay none.
    assert rename_in_lines([], {"x": "y"}) == []

    # A constant that nothing closes ends with its line.
    assert Code(["x = 'x &\n", "x = x\n"]).masked.split() == list("x=x=x")


def test_code_changes_at_one_place_come_in_their_order():
    code = Code(["x = y(1)  ! one\n"])
    code.change(4, 5, "z", 1)
    code.change(4, 4, "(", 0)
    assert code.write_lines() == ["x = (z(1)  ! one\n"]


def test_first_free_name_skips_whole_names_and_reserved_candidates():
    texts = [
        "Flat_fort_1 flat_fort_5",
        "FLAT_FORT_2 flat_fort_4_old x%flat_fort_4",
    ]
    candidates = (f"flat_fort_{i}" for i in range(1, 6))
    assert find_free_name(candidates, texts, {"flat_fort_3"}) == "flat_fort_4"


def test_loop_flags_and_counters_share_highest_suffix():
    names = Numbered.start_after(
        "fort_go_",
        "FORT_ON_1 fort_trip_3 fort_go_2 old_fort_go_8 fort_go_9_old",
        "fort_on_",
        "fort_trip_",
    )
    assert names.take_name() == "fort_go_4"
    assert names.take_name() == "fort_go_5"


def test_numbered_names_count_from_one():
    numbers = Numbered("fort_x")
    assert (
        numbers.next,
        numbers.take_name(),
        numbers.take(2),
        numbers.next,
    ) == (
        1,
        "fort_x1",
        2,
        4,
    )


def test_loop_knows_its_statements_and_how_it_counts():
    tree = parse_fortran_once(SOURCE)
    outer, inner, endless = (
        Loop(node) for node in walk(tree) if kind_of(node) == LOOP
    )
    assert Loop.match(outer.statement) is None
    assert Loop.match(outer.node) is not None
    assert outer.read_counting() == ("j", "1", "n", "1")
    assert inner.read_counting() == ("i", "n", "1", "- 1")
    assert (endless.variable, endless.limits, endless.read_counting()) == (
        None,
        [],
        None,
    )
    assert [loop.node for loop in outer.list_chain()] == [
        outer.node,
        inner.node,
    ]
    assert [loop.node for loop in outer.list_chain(1)] == [outer.node]
    assert inner.find_inner() is None
    assert [kind_of(item) for item in inner.list_body()] == ["If_Stmt"]
    assert not outer.runs_around_nests()
    assert kind_of(inner.end) == "End_Do_Stmt"


def test_node_knows_its_statement_and_what_it_stands_in():
    tree = parse_fortran_once(SOURCE)
    assignment = next(
        node for node in walk(tree) if kind_of(node) == "Assignment_Stmt"
    )
    statement = find_statement_of(assignment.items[0])
    assert kind_of(statement) == "If_Stmt"
    assert find_statement_of(statement) is statement
    assert is_inside(assignment, {LOOP}, tree)
    assert not is_inside(assignment, {"If_Construct"}, tree)
    assert tree in list(walk_ancestors(assignment))
    loops = [node for node in walk(tree) if kind_of(node) == LOOP]
    assert find_index_of(loops, loops[1]) == 1


def test_name_finds_reference_it_begins():
    tree = parse_fortran_once(SOURCE)
    target = next(
        node for node in walk(tree) if kind_of(node) == "Assignment_Stmt"
    ).items[0]
    array, subscripts = target.items
    assert find_parent_begun_by(array, "Part_Ref") is target
    assert find_parent_begun_by(array, "Data_Ref") is None
    assert find_parent_begun_by(subscripts.items[0], "Part_Ref") is None


def test_parent_pairs_reach_top_in_order():
    tree = parse_fortran_once(SOURCE)
    outer, inner, _ = (node for node in walk(tree) if kind_of(node) == LOOP)
    guard = next(node for node in walk(tree) if kind_of(node) == "If_Stmt")
    assignment = next(
        node for node in walk(tree) if kind_of(node) == "Assignment_Stmt"
    )

    assert list(walk_parent_pairs(assignment, inner)) == [
        (assignment, guard),
        (guard, inner),
    ]
    assert list(walk_parent_pairs(inner, inner)) == []
    assert list(walk_parent_pairs(tree)) == []

    other = parse_fortran_once(SOURCE)
    equal = next(node for node in walk(other) if kind_of(node) == LOOP)
    assert equal == outer
    assert equal is not outer
    pairs = list(walk_parent_pairs(inner))
    assert pairs[0] == (inner, outer)
    assert pairs[-1].parent is tree
    assert list(walk_parent_pairs(inner, equal)) == pairs


def test_loop_at_top_supplies_iterator_but_if_at_top_does_not_guard():
    source = dedent("""\
        subroutine fill(a)
          integer, allocatable :: a(:)
          integer :: i
          do i = 1, 4
            if (.not. allocated(a)) then
              a = [i]
            end if
          end do
        end subroutine
        """)
    tree = parse_fortran_once(source)
    loop, guard, assignment = (
        node
        for node in walk(tree)
        if kind_of(node) in {LOOP, "If_Construct", "Assignment_Stmt"}
    )
    iterator = next(node for node in walk(assignment) if str(node) == "i")

    assert _has_value(iterator, loop)
    assert not _has_value(iterator, guard)
    assert _allocates(assignment, "a", loop)
    assert not _allocates(assignment, "a", guard)
    assert not is_inside(assignment, {"If_Construct"}, guard)
    assert is_inside(assignment, {"If_Construct"}, loop)
    assert is_inside(assignment, {"If_Construct"}, assignment)


def test_parent_found_by_kind():
    tree = parse_fortran_once(SOURCE)
    guarded, counting = (
        node for node in walk(tree) if kind_of(node) == "Assignment_Stmt"
    )
    assert kind_of(find_parent_of_kind(guarded, "If_Stmt")) == "If_Stmt"
    assert find_parent_of_kind(counting, "If_Stmt") is None
    assert find_parent_of_kind(tree, "If_Stmt") is None


def test_parent_found_past_kinds():
    tree = parse_fortran_once(SOURCE)
    target = next(
        node for node in walk(tree) if kind_of(node) == "Assignment_Stmt"
    ).items[0]
    row = target.items[1].items[0]
    assert find_parent_past(row, {"Section_Subscript_List"}) is target
    assert find_parent_past(row, ()) is target.items[1]
    assert find_parent_past(tree, ()) is None


@pytest.mark.parametrize(
    ("statement", "targets"),
    [("target :: w(n)", {"w"}), ("TaRgEt :: W(2*n+1), T", {"w", "t"})],
)
def test_target_applies_only_to_listed_variables(statement, targets):
    source = dedent(f"""\
        subroutine s(w, n)
        integer :: n
        real :: w, t
        {statement}
        end subroutine
        """)
    given = read_separate_attributes(
        walk(parse_fortran_once(source)), {"Target_Stmt", "Pointer_Stmt"}
    )
    assert set(given) == targets
    assert given["w"]["Target_Stmt"] is not None
    if "t" in targets:
        assert given["t"] == {"Target_Stmt": None}


def test_separate_contiguous_applies_only_to_listed_entities():
    source = dedent("""\
        subroutine s(x, y, z)
        real :: x(:), y(:), z(:)
        contiguous :: x, z
        end subroutine
        """)
    given = read_separate_attributes(walk(parse_fortran_once(source)))
    assert given == dict.fromkeys(("x", "z"), {"Contiguous_Stmt": None})


def test_separate_statements_give_bounds_only_to_listed_entities():
    source = dedent("""\
        subroutine s(n)
        integer :: n, k
        parameter (k = 2)
        intent(in) :: n
        dimension c(k)
        equivalence (c(k), e)
        pointer (ip, p(n)), (iq, q)
        end subroutine
        """)
    given = read_separate_attributes(walk(parse_fortran_once(source)))
    assert set(given) == {"k", "n", "c", "e", "p", "q"}
    assert given["k"] == {"Parameter_Stmt": None}
    assert given["n"] == {"Intent_Stmt": None}
    assert given["e"] == {"Equivalence_Stmt": None}
    assert given["c"]["Equivalence_Stmt"] is None
    assert str(given["c"]["Dimension_Stmt"]) == "k"
    assert str(given["p"]["Cray_Pointer_Stmt"]) == "n"
    assert given["q"] == {"Cray_Pointer_Stmt": None}


def test_routine_declarations_and_calls_are_resolved():
    lines = SOURCE.splitlines(keepends=True)
    scope = next(list_routines(parse_fortran_once(SOURCE)))
    found = read_declarations(scope.node)
    assert found["a"].bounds == "n,n"
    assert found["n"].bounds is None
    assert found["a"].dtype == "REAL"
    assert declare(scope.node, lines, ["logical :: flag"]) == Edit.insert_after(
        5, ["    logical :: flag\n"]
    )
    assert find_local_candidate(scope, "s", {"m::s": 1}) == 1
    assert find_local_candidate(scope, "t", {"m::s": 1}) is None


def test_node_knows_parent_and_one_line_if():
    tree = parse_fortran_once(SOURCE)
    guarded, counting = (
        node for node in walk(tree) if kind_of(node) == "Assignment_Stmt"
    )
    assert kind_of(get_parent(counting)) == LOOP
    with pytest.raises(ValueError, match="stands in nothing"):
        get_parent(tree)

    assert kind_of(widen_to_one_line_if(guarded)) == "If_Stmt"
    assert widen_to_one_line_if(counting) is counting


@pytest.mark.parametrize("write", [collapse_blanks, write_text_of])
@pytest.mark.parametrize(
    ("text", "written"),
    [
        ("  a  +\n\tb ", "a + b"),
        ("f( 'a  b' ,  \"c  d\" )", "f( 'a  b' , \"c  d\" )"),
        # The doubled quote stands for one inside the constant.
        ("f('it''s  on',  x)", "f('it''s  on', x)"),
        ('f("it\'s  on",  x)', 'f("it\'s  on", x)'),
        # The quotes of a comment hold no constant.
        ("! don't  use  it's\nx  = 'a  b'", "! don't use it's x = 'a  b'"),
        ("!$omp  critical ! don't  wait", "!$omp critical ! don't wait"),
    ],
)
def test_blanks_collapse_outside_character_constants(write, text, written):
    assert write(text) == written


def test_tree_is_shared_until_one_takes_it_for_itself():
    from compiler.frontend.syntax import parse_fortran, take_fortran_tree

    text = dedent("""\
        module shared_tree
        contains
        subroutine s(a)
        real :: a
        a = 1
        end subroutine
        end module
        """)
    shared = parse_fortran(text)
    assert parse_fortran(text) is shared

    # Whoever takes the tree may change it: the next one to ask gets a tree of
    # its own.
    assert take_fortran_tree(text) is shared
    assert parse_fortran(text) is not shared
    assert str(take_fortran_tree(text)) == str(shared)


def test_lines_end_in_line_feed_alone():
    from compiler.source_analysis.editing import normalize_line_ends

    assert (
        normalize_line_ends("a = 1\r\nb = 2\rc = 3\x0c\n")
        == "a = 1\nb = 2 c = 3 \n"
    )


def test_inner_reference_can_change_when_outer_reference_stays():
    code = Code(["x = f(f(i)) + p % f(i) ! f(i)"])
    pattern = compile_name_pattern("f", r"\s*\(")
    for match, opening, closing in code.list_references(
        pattern, skip_components=True
    ):
        if closing is not None and code.text[opening + 1 : closing] == "i":
            code.change(match.start(), closing + 1, "x")
    assert code.write_lines() == ["x = f(x) + p % f(i) ! f(i)\n"]

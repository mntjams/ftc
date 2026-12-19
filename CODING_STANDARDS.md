# Coding standards

How the Python code of the compiler, under `compiler/`, and of the scripts, under `scripts/`, is written.
These rules are for a reviewer and for whoever writes the code.
The sections "READMEs" and "Comments" also hold for the READMEs and the workflows under `.github/`.

Write for a reader who knows Python, is new to this compiler, and has `GLOSSARY.md` at hand: a glossary term takes the
place of an explanation.

## Formatting and lint

`pyproject.toml` holds the formatting and lint rules, under `[tool.ruff]`. Code passes them when
`python -m ruff check .` and `python -m ruff format --check .`, run from the repository root, both pass.
The pre-commit hook `scripts/pre-commit` runs them.
The rules ruff checks are not repeated here.

Comments and docstrings wrap at 80 columns.

The pre-commit hook runs `scripts/check_standards.py` on staged Python changes under `compiler/` and `scripts/`, including tests.
It checks the 80-column limit with Ruff's W505 and covers exceptions such as trailing comments.
Under `compiler/` it also flags some positional reads of known fparser fields, `.parent` and `getattr(..., "parent", ...)` reads on
fparser nodes outside `compiler/frontend/syntax.py`, multiline Fortran built without `dedent` and the glossary words described below.
In `compiler/tests/` it flags `.replace` on a constant (see
[Changes to test sources fail where they match nothing](#changes-to-test-sources-fail-where-they-match-nothing)).
Existing findings in the same file can move to other lines without blocking a commit.
GitHub runs the same check on the whole change.
The pre-push hook runs it on each pushed commit against the remote's `main`.
`python scripts/check_standards.py --all` checks every module in the working folder.
`--summary` counts the violations of each rule; see [verification](docs/verification.md#coding-standards).

## Names over positions

Give a value a name where the reader would have to know what its position means:

- Use a `NamedTuple` or a frozen `@dataclass` where a tuple, or a dict of tuples of functions, would hold values whose
  meaning depends on their position.
- Read a part of an fparser node through a getter instead of indexing into its `items`.
- Read an fparser node's parent through a syntax parent reader (`get_parent`, `find_parent_of_kind`, `find_parent_past`,
  `find_parent_begun_by`, `walk_ancestors`, `walk_parent_pairs`) instead of `.parent` or `getattr(..., "parent", ...)`
  outside `compiler/frontend/syntax.py`.

Why: a name says what a value is, while a position has to be looked up every time the value is read.

```python
# Not this: what is the third element?
TYPES = [("real(8)", REAL, REAL, REAL)]


# This:
class Row(NamedTuple):
    """A Fortran type spec, and what each place returns for it."""

    type_spec: str
    declaration: ScalarType | Rejected
    function_result: ScalarType | Rejected
    array_constructor: ScalarType | Rejected


TYPES = [Row("real(8)", REAL, REAL, REAL)]
```

```python
# Not this: what is the fourth item?
suffix = statement.items[3]

# This:
suffix = get_header_suffix(statement)
```

```python
# Not this: open-codes parent narrowing.
parent = node.parent
if parent is not None and kind_of(parent) == "If_Stmt":
    ...

# This:
parent = find_parent_of_kind(node, "If_Stmt")
if parent is not None:
    ...
```

## Docstrings: a brief description and an example

A function's docstring opens with one short sentence that describes it. Then, where it helps, it shows a small
concrete example, such as what a construct lowers to or the Fortran a function writes.

A docstring covers what the caller needs. How other code works is documented at that code. Each fact appears once, in
the docstring or in a comment.

Why: the sentence says what the function is for, and the example shows what it does faster than more prose would.

```python
def write_declaration_source(type_spec: str) -> Source:
    """
    Write an entry routine that declares a local scalar of type `type_spec`.

    For `real(8)`:

    subroutine entry(a)
        real(8), intent(out) :: a(:)
        real(8) :: x
        a(1) = 1
    end subroutine entry
    """
```

## Base compiler decisions on Fortran rules

Name the fact that justifies the decision. Check whether the compiler already establishes it. Keep the rule in
one place and let each use decide what to do when the fact is unknown.

When reviewing a special case, ask which change to the example should change the decision. Test an equivalent
form and a nearby case where the rule no longer applies.

For example, a rewrite that requires a loop to count by one can use the same proof for `do i = 1, n` and
`do i = 1, n, 1`. The proof fails for `do i = 1, n, 2`. If the step is unknown, the rewrite needs a check
or must leave the loop alone.

## The plain expression over the special case

Write the plain expression when the special case it ignores is harmless.

Why: code that handles a case nobody would notice makes the reader look for a reason that is not there.

```python
# Not this: avoids a double space when `type_spec` is empty.
header = " ".join(word for word in ("pure", type_spec, "function f(i)") if word)

# This: Fortran ignores the extra space.
header = f"pure {type_spec} function f(i)"
```

## Empty lines between groups

A comment and the code below it, up to the next empty line, form one group. An empty line separates the groups: the
steps of a function, the fields of a class, the constants of a module.

Why: the reader sees where one step ends and the next begins, and which lines a comment explains.

```python
# Not this:
if key in frame.ancestors:
    raise CompilationError("recursive kernel calls are unsupported", location)
self.inline_calls += 1
bindings = dict(frame.bindings)

# This:
if key in frame.ancestors:
    raise CompilationError("recursive kernel calls are unsupported", location)

self.inline_calls += 1
bindings = dict(frame.bindings)
```

```python
# Not this:
class _Declaration:
    # The type of the variable, or of one element of an array.
    dtype: ScalarType
    # The number of axes: 0 for a scalar, 2 for `a(:, :)`.
    rank: int


# This:
class _Declaration:
    # The type of the variable, or of one element of an array.
    dtype: ScalarType

    # The number of axes: 0 for a scalar, 2 for `a(:, :)`.
    rank: int
```

## Function names contain a verb

A function does something, so its name starts with or contains a verb that says what it does, such as
`write_declaration_source` or `lower_assignment`. This applies to every function and method.

Why: a verb tells the reader what calling the function does, where a noun such as `assignment` could name a value.

## Fortran built in Python reads like the file

Code that builds Fortran source writes it as a multi-line `dedent(f"""...""")` string whose lines are the lines of
the file, not as pieces joined with `\n`.

Why: the reader sees the Fortran as it will appear in the file, without assembling it in their head.

```python
# Not this:
routines = "\n".join(
    [
        "subroutine entry(a)",
        "real(8), intent(out) :: a(:)",
        type_line,
        "a(1) = 1",
        "end subroutine entry",
        "",
    ]
)

# This:
routines = dedent(f"""\
    subroutine entry(a)
    real(8), intent(out) :: a(:)
    {type_line}
    a(1) = 1
    end subroutine entry
    """)
```

## Changes to test sources fail where they match nothing

A test changes a source it keeps in a constant with `replace_once` or `replace_all` of
`compiler/tests/text_support.py`, which fail where the old text does not occur as often as they say.

Why: `str.replace` returns the source unchanged where the old text does not occur, so the test runs on the source as
it was.

```python
# Not this: the constant's dedent left two spaces, so the six match nothing.
serial = IB_DYNAMICS.replace("      !$omp parallel do\n", "")

# This:
serial = replace_once(IB_DYNAMICS, ("  !$omp parallel do\n", ""))
```

## Glossary terms

Docstrings, comments and names use the terms of `GLOSSARY.md`, for example **Entry** and **Helper**, and not the
words it lists under _Avoid_. If no term fits, introduce one in `GLOSSARY.md`.

The standards check reads the glossary from the same revision as the Python code.
It matches whole words and phrases without regard to case, including regular plurals and words joined by underscores.
It leaves ordinary strings, including Fortran source, alone.
A preferred term such as **Runtime library** can contain a word on an _Avoid_ list.
If any entry gives a word or phrase a note in parentheses, a reviewer decides whether it fits.
This exception applies to the whole phrase. For example, `version` needs review but `helper_versions` fails the check.

Why: one word for one idea lets a reader trust that two places with the same word mean the same thing.

For example, a Fortran type as written is a **Type spec**, so a variable that holds one is `type_spec`, not
`spelling`.

## Leave out words that carry nothing

Names, comments and docstrings leave out words the meaning does not need, such as most articles ("a", "the") and
phrases like "Check that". Keep a word where the meaning would change without it.
A test's name leaves out every article: "a", "an" and "the".

Why: the fact comes first and takes fewer words to read.

```python
# Not this:
def test_the_header_gives_the_name_of_the_result(): ...


# This:
def test_header_gives_result_name(): ...
```

```python
# Not this:
"""
Check that a loop that sets the result of `f` cannot become an entry.
"""

# This:
"""
A loop setting `f`'s result cannot become an entry.
"""
```

## READMEs

A README says what a tool does for its reader and how to run it; how it works belongs in the code's comments.

```markdown
Not this:
GitHub runs it on every pull request, against the pull request's merge base with its base branch.

This:
GitHub runs it on every pull request.
```

## Comments

### Put comments above code

A comment goes on its own line above the code it explains, never at the end of a line of code.

Why: a comment at the end of a line makes a long line longer.

```python
# Not this:
NOT_A_RESULT_TYPE = Rejected(
    "unsupported function result type"
)  # raised when reading a function's header

# This:
# Raised when reading a function's header.
NOT_A_RESULT_TYPE = Rejected("unsupported function result type")
```

### Comment a field when it helps the reader

A field gets a comment when its name and type leave out something the reader needs: the form of its values, such as
`("flow", "outer::scale")` for a **Routine key**, when it is None, or what it is used for. A field whose name and type
say it all gets none.

Why: a comment that repeats the name is one more line to read, and it hides the comments that say something.

```python
# Not this:
# The name of the variable.
name: str

# This: the name and type say it all.
name: str

# This: the comment says what the values are and when it is None.
# The INTENT of a **Dummy argument**: "in", "out" or "inout".
# None when the variable is not a dummy argument.
intent: str | None
```

### Comment format

Each line in a comment block is at most one sentence.
A line in comment block can be empty (vertical visual separator).
A long sentence may continue on the next line.

Why: the reader takes in one fact per line, and a changed sentence does not rewrap the sentences around it.

```python
# Not this:

# The value of an expression while it is lowered. It is an `Expr` for a scalar
# and a `_FixedVector` for an array expression. A `_PrivateArray` is storage,
# not a value.
_Value = Expr | _FixedVector

# This:

# The value of an expression while it is lowered.
# Is either:
# - Expr - a scalar
# - _FixedVector - an array expression
#
# A `_PrivateArray` is storage, not a value.
_Value = Expr | _FixedVector
```

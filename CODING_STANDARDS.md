# Coding standards

Apply these rules to Python under `compiler/` and `scripts/`, including tests.
The [test name rule](#leave-out-words-that-carry-nothing) also applies to `containers/tests/`.
The [directory listing rule](#directory-listing-order) applies only to `compiler/tests/` and `containers/tests/`.
See [Markdown](#markdown) for repository docs.
[READMEs](#readmes) and [Comments](#comments) also apply to repository READMEs and workflows under `.github/`.

Write for a Python reader new to FTC. Use [glossary terms](GLOSSARY.md) in place of repeated explanations.

## Clarity and consistency

Choose the simplest correct implementation a reader can follow. In documentation, keep the details
readers need for the task. Use an example when it makes a rule easier to apply.

- **Related cases** — Apply the same rule to equivalent cases. Use consistent names, formatting and
  structure. Explain what makes an exception necessary.
- **Functions** — Extract a step when its name lets readers follow the caller without reading the details.
  Keep steps together when readers would have to follow a chain of calls to understand one decision.
- **Repetition** — Give a shared decision one implementation. In tests, share repeated setup and
  keep each case's inputs next to its expected results.
- **Assumptions** — Keep each assumption in one place. Read configurable values from the settings
  that define them. For example, the standards checker reads `max-doc-length` from `pyproject.toml`.
- **Performance** — Choose data structures and algorithms that fit the expected operations and
  input sizes. Avoid unnecessary work and allocations. When clarity and performance compete,
  explain the choice in a comment or docstring. Describe the trade-off and any timing or memory
  measurements in the related issue or PR.
- **Completeness** — Handle every case of the [Fortran that FTC accepts](docs/adr/0001-supported-fortran.md)
  and refuse the rest with a reason. Document the assumptions readers need to understand why the code works.
- **Minimalism** — Limit the scope of a change to the smallest set of files and lines.

## Formatting and lint

Wrap comments and docstrings at 80 columns, including trailing comments.
Follow [Ruff settings](pyproject.toml). From the repository root, run `scripts/pre-commit`
for lint, formatting, glossary and staged standards checks.

See [verification](docs/verification.md#coding-standards) for check scope, commands and exit codes.

## Names over positions

Give a value a name where the reader would have to know what its position means:

- Use a `NamedTuple` or a frozen `@dataclass` where a tuple, or a dict of tuples of functions, would hold values whose
  meaning depends on their position.
- Read a part of an fparser node through a getter instead of indexing into its `items`.
- Read an fparser node's parent through a syntax parent reader (`get_parent`, `find_parent_of_kind`, `find_parent_past`,
  `find_parent_begun_by`, `walk_ancestors`, `walk_parent_pairs`) instead of `.parent` or `getattr(..., "parent", ...)`
  outside `compiler/frontend/syntax.py`.
  [Pyright](docs/verification.md#types) checks typed reads of `.parent`.
  Use these readers for dynamic or untyped access too, where Pyright can miss a read.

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

Start with one short sentence for the caller. Add a concrete example when useful,
such as the Fortran the function writes. Explain other code where it lives.
State each fact once, in the docstring or a comment.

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

## Treat equivalent Fortran forms alike

Identify the property that matters for a compiler decision. Check whether the compiler already
establishes it. Keep the rule in one place and let each caller decide how to handle an unknown result.

List the forms that a check accepts, not those it excludes, so that a form nobody thought of
gives an unknown result. Test an equivalent form and a nearby case where the rule no longer applies.

Ask the [shared answer](docs/change-analyses.md#what-does-a-statement-do) what a statement reads, changes or calls.
A list of two or more kinds of statements elsewhere needs a reason above it, which
[a test](compiler/tests/test_statement_kinds.py) checks:

```python
# What a nest may hold beside its loops.
# Own statement list: what the rewrite can write.
_PLAIN = frozenset({"Assignment_Stmt", "If_Stmt"})
```

> **Example — A rewrite that requires a loop step of one**
>
> - `do i = 1, n` — The step defaults to one.
> - `do i = 1, n, 1` — The explicit step meets the same requirement.
> - `do i = 1, n, 2` — The step is two. Leave the loop unchanged.
> - `do i = 1, n, step` — If the step is unknown, generate a runtime check so the rewritten loop
>   runs only when `step == 1`, or leave the loop unchanged.

**Limit the tests.** Prefer programs whose output is compared with the native program over expected
generated text. Test combinations of properties only where a wrong decision can give wrong results.
There, [cover every pair](docs/verification.md#pairwise-tests) and keep each combination that has failed.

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

## Compiler test sources

- Put standalone programs and substantial static inputs in `compiler/tests/sources/<feature>/`.
  Name files after their cases. When a case has several files, keep them together,
  as in `resident/workspace/main.f90` and `resident/workspace/worker.cu`.
- Share the same input across native and CUDA tests. Keep complete applications in `compiler/tests/apps/`.
- Keep short examples beside their assertions and generate parameterized inputs in Python.
  Choose the form that makes the case easiest to read.
- Resolve paths through [source_paths.py](compiler/tests/source_paths.py). Compile checked-in files directly.
  Use a private copy for edits or a required layout. Keep generated files, modules, objects, executables
  and logs in the test's temporary directory.

## Directory listing order

The first file in a directory listing can differ between filesystems.
In compiler and container tests, avoid `next(directory.glob("*.f90"))` and `os.listdir(path)[0]`.

- Expect exactly one match? Unpack it with `(only,) = directory.glob("*.f90")`.
- Need the first file by name? Sort first with `sorted(directory.glob("*.f90"))[0]`.

## Fortran built in Python reads like the file

Keep large static inputs and complete applications in [separate source files](#compiler-test-sources).
When Python generates Fortran, use a multiline `dedent(f"""...""")` string with one line per source line.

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

## Glossary terms

Docstrings, comments and names use the terms of `GLOSSARY.md`, for example **Entry** and **Helper**, and not the
words it lists under _Avoid_. If no term fits, introduce one in `GLOSSARY.md`.

The standards check reads the glossary from the same revision as the Python code.
It matches whole words and phrases without regard to case, including regular plurals and words joined by underscores.
It leaves ordinary strings, including Fortran source, alone.
A preferred term such as **Runtime library** can contain a word on an _Avoid_ list.
Keep Fortran terms such as **Procedure pointer** and **Procedure declaration**.
The check also recognizes Fortran syntax such as `procedure(work_i) :: work` and fparser names such as
`Procedure_Stmt`. Use **Routine** for the FTC concept, even on the same line.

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

## Markdown

Make the subject easy to find.

- **Paragraphs** — Lead with the main idea.
- **Code** — Put inline code such as `--help` in backticks.
- **Lists and tables** — Prefer a list or table for several items. Lead each item or row with what
  readers look for, such as a command or option, then describe it briefly.
- **Emphasis** — Use **bold** or _italics_ when they help readers spot a key point.

### READMEs

A README explains what the tool does and how to run it. Put implementation details in code comments.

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

Comment on a field only when its name and type leave out something useful.
For example, show the form of a **Routine key** (`("flow", "outer::scale")`),
explain when a value is `None` or describe how callers use it.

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

Use at most one sentence per comment line. Wrap long sentences and leave blank
comment lines between groups. This keeps edits local to the changed sentence.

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

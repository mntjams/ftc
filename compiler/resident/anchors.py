"""Find places in Fortran source text: anchors, procedures and calls.

An anchor is a piece of the original text. It is matched exactly when it
occurs once, and otherwise by its tokens, so reformatting and comment edits
do not lose it. Every lookup must identify exactly one place.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from fparser.two.Fortran2003 import Program
from fparser.two.utils import walk

from compiler.frontend import syntax
from compiler.frontend.syntax import item_span


def _sanitize_for_parse(text: str) -> str:
    """Blank the preprocessor's lines and stand in for its macros, keeping line numbers."""
    lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("#"):
            lines.append("\n" if line.endswith("\n") else "")
        else:
            lines.append(
                line.replace("__FILE__", "'__FILE__'").replace("__LINE__", "0")
            )
    return "".join(lines)


def parse_fortran(text: str) -> Program:
    """The tree of Fortran text that may not have been preprocessed (see ``syntax.parse_fortran``).

    Text that still carries preprocessor lines is retried with those lines
    blanked.
    """
    try:
        return syntax.parse_fortran(text)
    except Exception:
        return syntax.parse_fortran(_sanitize_for_parse(text))


def strip_inline_comment(line: str) -> tuple[str, str]:
    """Split a Fortran line into (code, comment) respecting quotes and !$omp."""
    in_single = False
    in_double = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "'" and not in_double:
            if in_single and i + 1 < len(line) and line[i + 1] == "'":
                i += 2
                continue
            in_single = not in_single
        elif ch == '"' and not in_single:
            if in_double and i + 1 < len(line) and line[i + 1] == '"':
                i += 2
                continue
            in_double = not in_double
        elif ch == "!" and not in_single and not in_double:
            if line[i:].lower().startswith("!$omp"):
                return line, ""
            return line[:i], line[i:]
        i += 1
    return line, ""


def logical_lines(text: str) -> list[str]:
    """Join Fortran '&' line continuations into logical lines."""
    raw_lines = text.splitlines()
    logical: list[str] = []
    current = ""
    continuing = False
    for raw in raw_lines:
        code, comment = strip_inline_comment(raw)
        stripped = code.rstrip()
        if continuing:
            lead = stripped.lstrip()
            if lead.startswith("&"):
                lead = lead[1:]
            piece = lead
        else:
            piece = stripped
        has_cont = piece.endswith("&")
        if has_cont:
            piece = piece[:-1].rstrip()
        if continuing:
            current = (
                f"{current} {piece}".strip()
                if current and piece
                else (current or piece)
            )
        else:
            current = piece + (comment if not has_cont and comment else "")
        if has_cont:
            continuing = True
        else:
            logical.append(current)
            current = ""
            continuing = False
    if continuing or current:
        logical.append(current)
    return logical


_TOKEN_SPEC = re.compile(
    r"""
    (?P<string>'(?:''|[^'])*'|"(?:""|[^"])*")
    | (?P<omp>!\$omp\b[^\n]*)
    | (?P<comment>![^\n]*)
    | (?P<dotop>\.[a-z_]+\.)
    | (?P<two>::|/=|==|<=|>=|=>|\*\*|//)
    | (?P<word>[a-z_][a-z0-9_]*)
    | (?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[ed][+-]?\d+)?(?:_[a-z0-9_]+)?)
    | (?P<punct>[()\[\],=+\-*/%:])
    | (?P<ws>\s+)
    | (?P<other>.)
    """,
    re.IGNORECASE | re.VERBOSE,
)

_COMPOUND_NEXT = {
    "end": {
        "do",
        "if",
        "subroutine",
        "function",
        "module",
        "block",
        "select",
        "associate",
        "type",
    },
    "else": {"if"},
}


# A character of a name or a number.
_WORD = re.compile(r"\w")


def _tokenize_line(
    line: str, *, preserve_comments: bool
) -> list[tuple[str, str]]:
    """Tokenize one logical Fortran line into (kind, raw_text) pairs."""
    tokens: list[tuple[str, str]] = []
    raw_tokens: list[tuple[str, str]] = []
    for match in _TOKEN_SPEC.finditer(line):
        kind = match.lastgroup
        # Every alternative of the pattern is a named group.
        assert kind is not None
        value = match.group()
        if kind == "ws":
            continue
        if kind == "comment" and not preserve_comments:
            continue
        raw_tokens.append((kind, value))

    i = 0
    while i < len(raw_tokens):
        kind, value = raw_tokens[i]
        if (
            kind == "word"
            and value.lower() in _COMPOUND_NEXT
            and i + 1 < len(raw_tokens)
        ):
            nkind, nval = raw_tokens[i + 1]
            if (
                nkind == "word"
                and nval.lower() in _COMPOUND_NEXT[value.lower()]
            ):
                tokens.append(("compound", f"{value.lower()}:{nval.lower()}"))
                i += 2
                continue
        if kind == "word" and value.lower() in {
            "enddo",
            "endif",
            "endsubroutine",
            "endfunction",
            "endmodule",
            "endblock",
            "endselect",
            "endassociate",
            "endtype",
            "elseif",
        }:
            prefix = "else" if value.lower().startswith("else") else "end"
            suffix = value.lower()[len(prefix) :]
            tokens.append(("compound", f"{prefix}:{suffix}"))
            i += 1
            continue
        tokens.append((kind, value))
        i += 1
    return tokens


def _token_to_regex(kind: str, value: str) -> str:
    if kind == "compound":
        prefix, suffix = value.split(":", 1)
        return rf"\b{re.escape(prefix)}\s*{re.escape(suffix)}\b"
    if kind == "omp":
        sub = [
            _token_to_regex(k, v)
            for k, v in _tokenize_line(value[5:], preserve_comments=False)
        ]
        return r"!\$omp" + (r"\s+" + r"\s*".join(sub) if sub else r"")
    if kind == "comment":
        body = " ".join(value[1:].split())
        if not body:
            return r"![^\n]*"
        words = [re.escape(part) for part in body.split()]
        return r"!\s*" + r"\s+".join(words)
    if kind in {"word", "number"}:
        return rf"\b{re.escape(value)}\b"
    return re.escape(value)


def _build_line_regex(tokens: list[tuple[str, str]]) -> str:
    if not tokens:
        return ""
    parts = [_token_to_regex(tokens[0][0], tokens[0][1])]
    wordlike = {"word", "number", "compound", "dotop"}
    sep_opt = r"(?:\s|&\s*(?:![^\n]*)?\r?\n\s*&?)*"
    sep_req = r"(?:\s|&\s*(?:![^\n]*)?\r?\n\s*&?)+"
    for (pk, _), (ck, cv) in zip(tokens, tokens[1:], strict=False):
        sep = sep_req if (pk in wordlike and ck in wordlike) else sep_opt
        parts.append(sep + _token_to_regex(ck, cv))
    return "".join(parts)


def _comment_mask(text: str) -> list[bool]:
    """Compute per-character boolean mask indicating characters inside non-OMP comments."""
    mask = [False] * len(text)
    in_single = False
    in_double = False
    in_comment = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\n":
            in_single = False
            in_double = False
            in_comment = False
            i += 1
            continue
        if in_comment:
            mask[i] = True
            i += 1
            continue
        if ch == "'" and not in_double:
            if in_single and i + 1 < n and text[i + 1] == "'":
                i += 2
                continue
            in_single = not in_single
        elif ch == '"' and not in_single:
            if in_double and i + 1 < n and text[i + 1] == '"':
                i += 2
                continue
            in_double = not in_double
        elif ch == "!" and not in_single and not in_double:
            if not text[i:].lower().startswith("!$omp"):
                in_comment = True
                mask[i] = True
        i += 1
    return mask


def _find_token_matches(
    text: str, anchor: str, *, preserve_comments: bool
) -> list[tuple[int, int]]:
    logical = logical_lines(anchor)
    stmt_regexes: list[str] = []
    for line in logical:
        tokens = _tokenize_line(line, preserve_comments=preserve_comments)
        if tokens:
            stmt_regexes.append(_build_line_regex(tokens))
    if not stmt_regexes:
        return []

    has_nl = "\n" in anchor
    whole_line = has_nl or anchor[:1] in {" ", "\t"}
    if len(stmt_regexes) == 1:
        body = stmt_regexes[0]
    else:
        between = r"[ \t]*(?:![^\n]*)?\r?\n(?:\s*(?:![^\n]*)?\r?\n)*[ \t]*"
        body = between.join(stmt_regexes)

    if whole_line:
        prefix = r"(?im)^[ \t]*"
        suffix = r"[ \t]*(?:![^\n]*)?\r?\n" if anchor.endswith("\n") else r""
    else:
        prefix = r"(?im)"
        suffix = r""

    pattern = re.compile(prefix + body + suffix)
    anchor_has_comment = anchor.lstrip().startswith(
        "!"
    ) and not anchor.lstrip().lower().startswith("!$omp")
    mask = None if anchor_has_comment else _comment_mask(text)

    matches: list[tuple[int, int]] = []
    for m in pattern.finditer(text):
        start, end = m.span()
        if mask is not None and start < len(mask) and mask[start]:
            continue
        # Ensure inline expression anchors do not match starting inside a comment.
        if (
            mask is not None
            and not whole_line
            and any(mask[pos] for pos in range(start, end))
        ):
            continue
        matches.append((start, end))
    return matches


def _exact_matches(text: str, anchor: str) -> list[tuple[int, int]]:
    """Where the text of ``anchor`` stands in ``text`` as it is written, as code that is not part of longer names."""
    if not anchor:
        return []
    commented = any(
        strip_inline_comment(line)[1].strip() for line in anchor.splitlines()
    )
    mask = None if commented else _comment_mask(text)
    found: list[tuple[int, int]] = []
    start = text.find(anchor)
    while start != -1:
        end = start + len(anchor)
        inside_name = (
            _WORD.match(anchor[0])
            and start > 0
            and _WORD.match(text[start - 1])
        ) or (
            _WORD.match(anchor[-1])
            and end < len(text)
            and _WORD.match(text[end])
        )
        if not inside_name and not (mask is not None and mask[start]):
            found.append((start, end))
        start = text.find(anchor, start + 1)
    return found


def find_unique_span(
    text: str, anchor: str, *, message: str | None = None
) -> tuple[int, int]:
    """Locate ``anchor`` uniquely in ``text``, tolerating formatting and comment edits.

    The anchor's own text counts where it stands as code: not inside a
    comment, unless the anchor is one, and not as a part of longer names.
    """
    exact = _exact_matches(text, anchor)
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(
            message
            or f"Expected exactly one occurrence of the anchor: {anchor!r}"
        )

    has_plain_comment = any(
        strip_inline_comment(line)[1].strip() for line in anchor.splitlines()
    )
    if has_plain_comment:
        matches = _find_token_matches(text, anchor, preserve_comments=True)
        if len(matches) == 1:
            return matches[0]
    matches = _find_token_matches(text, anchor, preserve_comments=False)
    if len(matches) == 1:
        return matches[0]

    # Allow optional trailing procedure/module name on END SUBROUTINE / END MODULE anchors.
    end_match = re.fullmatch(
        r"\s*end\s*(subroutine|function|module)\s+[a-z_][a-z0-9_]*\s*\n?",
        anchor,
        re.IGNORECASE,
    )
    if end_match:
        stripped_anchor = re.sub(
            r"(end\s*(?:subroutine|function|module))\s+[a-z_][a-z0-9_]*",
            r"\1",
            anchor,
            flags=re.IGNORECASE,
        )
        matches = _find_token_matches(
            text, stripped_anchor, preserve_comments=False
        )
        if len(matches) == 1:
            return matches[0]

    raise ValueError(
        message or f"Expected exactly one occurrence of the anchor: {anchor!r}"
    )


def line_char_offsets(text: str) -> list[tuple[int, int]]:
    """Return 1-indexed line offsets ``[(line_start, line_end_no_nl), ...]``."""
    offsets: list[tuple[int, int]] = [(0, 0)]  # dummy index 0
    pos = 0
    for line in text.splitlines(keepends=True):
        no_nl = line.rstrip("\r\n")
        offsets.append((pos, pos + len(no_nl)))
        pos += len(line)
    return offsets


def find_routine_span(
    text: str, name: str, *, kind: str = "subroutine"
) -> tuple[int, int]:
    """Return ``(start_char, end_char)`` for the named Fortran subroutine or function."""
    target = name.lower()
    sub_kind = (
        "Subroutine_Subprogram"
        if kind == "subroutine"
        else "Function_Subprogram"
    )
    stmt_kind = "Subroutine_Stmt" if kind == "subroutine" else "Function_Stmt"
    end_kind = (
        "End_Subroutine_Stmt" if kind == "subroutine" else "End_Function_Stmt"
    )

    try:
        tree = parse_fortran(text)
    except Exception:
        tree = None

    if tree is not None:
        top_matches: list[tuple[int, int]] = []
        all_matches: list[tuple[int, int]] = []
        offsets = line_char_offsets(text)
        for node in walk(tree):
            if type(node).__name__ != sub_kind:
                continue
            stmt = next(
                (c for c in node.content if type(c).__name__ == stmt_kind), None
            )
            end_stmt = next(
                (
                    c
                    for c in reversed(node.content)
                    if type(c).__name__ == end_kind
                ),
                None,
            )
            if stmt is None or end_stmt is None or len(stmt.items) < 2:
                continue
            if str(stmt.items[1]).lower() != target:
                continue
            s_line = item_span(stmt)[0]
            e_line = item_span(end_stmt)[1]
            char_span = (offsets[s_line][0], offsets[e_line][1])
            all_matches.append(char_span)
            parent_type = type(getattr(node, "parent", None)).__name__
            if parent_type not in {"Internal_Subprogram_Part"}:
                top_matches.append(char_span)
        chosen = top_matches if top_matches else all_matches
        if len(chosen) == 1:
            return chosen[0]
        if len(chosen) > 1:
            raise ValueError(f"Expected one complete original {name} procedure")

    # Fallback line scanner if raw syntax contains unsupported preprocessor blocks.
    start_pat = re.compile(
        rf"(?im)^[ \t]*(?:(?:pure|elemental|recursive|impure|module)\s+)*{kind}\s+{re.escape(name)}\b(?:\s*\(|[ \t]*(?:!.*)?$)"
    )
    starts = list(start_pat.finditer(text))
    if len(starts) == 1:
        named_end = re.search(
            rf"(?im)^[ \t]*end\s*{kind}\s+{re.escape(name)}\b[^\n]*",
            text[starts[0].end() :],
        )
        end = named_end or re.search(
            rf"(?im)^[ \t]*end\s*{kind}[ \t]*(?:!.*)?$",
            text[starts[0].end() :],
        )
        if end is not None:
            return starts[0].start(), starts[0].end() + end.end()
    raise ValueError(f"Expected one complete original {name} procedure")


def split_top_level_args(arg_str: str) -> list[str]:
    args: list[str] = []
    cur: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    i = 0
    while i < len(arg_str):
        ch = arg_str[i]
        if ch == "'" and not in_double:
            in_single = not in_single
            cur.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            cur.append(ch)
        elif not in_single and not in_double:
            if ch in "([":
                depth += 1
                cur.append(ch)
            elif ch in ")]":
                depth = max(0, depth - 1)
                cur.append(ch)
            elif ch == "&":
                # Skip continuation marker and following newline/comment/leading &
                rest = arg_str[i + 1 :]
                nl = rest.find("\n")
                if nl != -1:
                    i += 1 + nl
                    after = arg_str[i + 1 :].lstrip(" \t")
                    skip = len(arg_str[i + 1 :]) - len(after)
                    if after.startswith("&"):
                        skip += 1
                    i += skip
            elif ch == "," and depth == 0:
                args.append(" ".join("".join(cur).split()))
                cur = []
                i += 1
                continue
            else:
                cur.append(ch)
        else:
            cur.append(ch)
        i += 1
    tail = " ".join("".join(cur).split())
    if tail or args:
        args.append(tail)
    return args


class CallSpan(NamedTuple):
    """A CALL statement in a text: where it starts and ends, its text, and its arguments."""

    start: int
    end: int
    text: str
    arguments: list[str]


def find_all_calls(text: str, callee_name: str) -> list[CallSpan]:
    """Find all non-comment ``call <callee_name>(...)`` occurrences in ``text``."""
    mask = _comment_mask(text)
    pattern = re.compile(
        rf"(?im)(?:^[ \t]*|(?<=\))[ \t]*)call\s+{re.escape(callee_name)}(?![\w%])"
    )
    results: list[CallSpan] = []
    n = len(text)
    for m in pattern.finditer(text):
        call_start = m.start()
        if call_start < len(mask) and mask[call_start]:
            continue
        pos = m.end()
        # Skip whitespace and line continuations between callee name and '('
        while pos < n:
            if text[pos] in " \t":
                pos += 1
            elif text[pos] == "&":
                nl = text.find("\n", pos)
                if nl == -1:
                    pos = n
                else:
                    pos = nl + 1
                    while pos < n and text[pos] in " \t&":
                        pos += 1
            else:
                break
        if pos >= n or text[pos] != "(":
            # A call without arguments ends with the procedure's name.
            results.append(
                CallSpan(call_start, m.end(), text[call_start : m.end()], [])
            )
            continue
        depth = 0
        in_single = False
        in_double = False
        in_comment = False
        arg_start = pos + 1
        end_pos = None
        i = pos
        while i < n:
            ch = text[i]
            if ch == "\n":
                in_comment = False
                i += 1
                continue
            if in_comment:
                i += 1
                continue
            if ch == "'" and not in_double:
                if in_single and i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                in_single = not in_single
            elif ch == '"' and not in_single:
                if in_double and i + 1 < n and text[i + 1] == '"':
                    i += 2
                    continue
                in_double = not in_double
            elif not in_single and not in_double:
                if ch == "!":
                    in_comment = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end_pos = i + 1
                        break
            i += 1
        if end_pos is None or text[end_pos:].lstrip(" \t").startswith("%"):
            # Unclosed, or a call of a procedure that an element of the array binds: call cells(i)%update(...).
            continue
        args = split_top_level_args(text[arg_start : end_pos - 1])
        results.append(
            CallSpan(call_start, end_pos, text[call_start:end_pos], args)
        )
    return results


def find_call_span(text: str, callee_name: str) -> CallSpan:
    """Locate the one ``call <callee_name>(...)`` statement of ``text``."""
    matches = find_all_calls(text, callee_name)
    if len(matches) != 1:
        raise ValueError(f"Expected one call to {callee_name}")
    return matches[0]

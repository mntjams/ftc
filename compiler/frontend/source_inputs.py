"""The source files of an analysis: their text, read once, and its hash."""

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from io import StringIO
from pathlib import Path

from fparser.common.readfortran import FortranReaderBase
from fparser.two.Fortran2003 import Program
from fparser.two.utils import FortranSyntaxError

from compiler.frontend.syntax import (
    open_file_reader,
    parse_fortran,
    run_parser,
    take_fortran_tree,
)
from compiler.ir import CompilationError, FileLine, SourceLocation

# The suffixes of free-form sources, which the parser reads without a file.
_FREE_FORM = frozenset({".f90", ".f95", ".f03", ".f08"})


class SourceInputs:
    """
    The source files of an analysis, each read when the analysis starts.

    ``sources`` maps the path of each file to the hash of what was read.
    Creating one raises ``CompilationError`` if a file cannot be read.
    """

    def __init__(self, paths: Iterable[Path]):
        try:
            self.paths = list(
                dict.fromkeys(path.resolve(strict=True) for path in paths)
            )
            raw = {str(path): path.read_bytes() for path in self.paths}
            self.sources = {
                path: sha256(data).hexdigest() for path, data in raw.items()
            }
            self.texts = {
                path: data.decode().replace("\r\n", "\n").replace("\r", "\n")
                for path, data in raw.items()
            }
        except (OSError, UnicodeError) as error:
            raise CompilationError(
                "original analysis source is unavailable"
            ) from error

    def parse(self, path: Path, *, shared: bool = False) -> Program:
        """
        Parse a source into a tree that is the analysis's own: it may change it,
        unless it asks for the ``shared`` one, which the passes read.

        The parser consumes the exact bytes already hashed. A free-form
        source is read as the passes read their texts, and the tree their
        last parse of it left is taken; the filename of any other determines
        its form. An INCLUDE line stays an INCLUDE statement. Invalid Fortran
        raises ``CompilationError``.
        """
        text = self.texts[str(path)]
        try:
            if path.suffix.lower() in _FREE_FORM:
                return (parse_fortran if shared else take_fortran_tree)(text)

            return run_parser(lambda: _open_file_reader(text, path))
        except FortranSyntaxError as error:
            raise CompilationError(
                f"invalid Fortran syntax: {error}",
                SourceLocation(FileLine(str(path)), ()),
            ) from error


def _open_file_reader(text: str, path: Path) -> FortranReaderBase:
    """Open a reader of ``text`` as the file ``path`` would be read."""
    source = StringIO(text)
    source.name = str(path)
    return open_file_reader(source)

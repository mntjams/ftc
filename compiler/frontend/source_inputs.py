"""The source files of an analysis: their text, read once, and its hash."""

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from io import StringIO
from pathlib import Path

from fparser.common.readfortran import FortranFileReader
from fparser.two.Fortran2003 import Program
from fparser.two.utils import FortranSyntaxError

from compiler.frontend.syntax import parser, take_fortran_tree
from compiler.ir import CompilationError, SourceLocation

# The suffixes of free-form sources, which the parser reads without a file.
_FREE_FORM = frozenset({".f90", ".f95", ".f03", ".f08"})


class SourceInputs:
    """Each file is read when the analysis starts; ``sources`` maps its path to the hash of what was read."""

    def __init__(self, paths: Iterable[Path]):
        try:
            self.paths = list(
                dict.fromkeys(path.resolve(strict=True) for path in paths)
            )
            raw = {str(path): path.read_bytes() for path in self.paths}
            self.sources = {
                path: sha256(data).hexdigest() for path, data in raw.items()
            }
            self._texts = {
                path: data.decode().replace("\r\n", "\n").replace("\r", "\n")
                for path, data in raw.items()
            }
        except (OSError, UnicodeError) as error:
            raise CompilationError(
                "original analysis source is unavailable"
            ) from error

    def parse(self, path: Path) -> Program:
        """The tree of a source, the analysis's own: it may change it.

        The parser consumes the exact bytes already hashed. A free-form
        source is read as the passes read their texts, and the tree their
        last parse of it left is taken; the filename of any other determines
        its form and where its INCLUDE lines are looked up.
        """
        text = self._texts[str(path)]
        try:
            if path.suffix.lower() in _FREE_FORM:
                return take_fortran_tree(text)
            source = StringIO(text)
            source.name = str(path)
            return parser()(FortranFileReader(source, ignore_comments=False))
        except FortranSyntaxError as error:
            raise CompilationError(
                f"invalid Fortran syntax: {error}", SourceLocation(str(path))
            ) from error

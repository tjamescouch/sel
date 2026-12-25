"""Selection Calculus: a terse, QWERTY-friendly language for optimization."""
from .lexer import LexError, tokenize
from .parser import ParseError, parse, parse_expr
from .printer import to_ascii, to_unicode
from .tree import dump


def __getattr__(name):
    # The runtime pulls in JAX; load it only when asked for.
    if name in ("Program", "load"):
        from . import program
        return getattr(program, name)
    if name in ("SelError", "DataSet", "Witness"):
        from . import values
        return getattr(values, name)
    if name in ("SelMutator", "Mutant", "Site"):
        from . import mutator
        return getattr(mutator, name)
    raise AttributeError(name)


__all__ = ["LexError", "ParseError", "tokenize", "parse", "parse_expr",
           "to_ascii", "to_unicode", "dump", "Program", "load", "SelError", "DataSet", "Witness",
           "SelMutator", "Mutant", "Site"]

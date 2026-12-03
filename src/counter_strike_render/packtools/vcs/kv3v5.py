"""Shim: packtools/kv3v5.py under the `vcs/` name the harness lineage used.

Executes the parent file's source in this module's namespace instead of
`from kv3v5 import *`: vmat_extract.py puts `vcs/` itself on sys.path, so a
by-name import from here would resolve back to this file (circular)."""
import os as _os

_p = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                   "kv3v5.py")
with open(_p) as _fh:
    exec(compile(_fh.read(), _p, "exec"))

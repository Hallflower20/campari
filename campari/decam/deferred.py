"""Imports that are put off until something uses them.

`snappl.psf` imports `stpsf`, the PSF package for Webb and Roman, which DECam fits never use. That imports `pysiaf`,
which asks github.com for its latest version when it is imported, without a timeout. A connection that stalls then
blocks the process before its first line of output. On 2026-12-23 the eight fit_batch processes of a job all waited 50
minutes at this point.
"""

import importlib
import sys
import types


class _DeferredModule(types.ModuleType):
    """Stands in for a module in sys.modules, and imports the real one when an attribute of it is asked for."""

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)  # tools that look through sys.modules must not trigger the import
        if sys.modules.get(self.__name__) is self:
            del sys.modules[self.__name__]
        return getattr(importlib.import_module(self.__name__), name)


def defer_import(name):
    """Make `import name` free and silent until the module is used. No effect if it is already imported."""
    if name not in sys.modules:
        sys.modules[name] = _DeferredModule(name)


def defer_unused():
    """Call before the first import of snappl.psf."""
    defer_import("stpsf")

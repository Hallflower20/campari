import subprocess
import sys

import pytest

CHECK = """
import socket, sys
def refuse(self, address):
    raise SystemExit(f"tried to connect to {address}")
real = socket.socket.connect
def connect(self, address):
    return real(self, address) if self.family == socket.AF_UNIX else refuse(self, address)
socket.socket.connect = connect
def lookup(host, *args, **kwargs):
    raise SystemExit(f"looked up {host}")
socket.getaddrinfo = lookup
MODULE
from campari.decam.runner import preload
preload()
assert "pysiaf" not in sys.modules
"""


@pytest.mark.parametrize("module", ["campari.decam.psf", "campari.decam.fit_batch", "campari.decam.runner"])
def test_a_fit_starts_without_network(module):
    code = CHECK.replace("MODULE", f"import {module}")
    done = subprocess.run([sys.executable, "-s", "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]


def test_deferred_module_is_imported_on_use():
    code = ("import sys\nfrom campari.decam.deferred import defer_import\ndefer_import('colorsys')\n"
            "import colorsys\nassert type(colorsys).__name__ == '_DeferredModule'\n"
            "assert not hasattr(colorsys, '__file__')\n"
            "assert colorsys.rgb_to_hsv(1, 1, 1) == (0.0, 0.0, 1)\n"
            "assert type(sys.modules['colorsys']).__name__ == 'module'\n"
            "import colorsys\nassert colorsys.rgb_to_hls(0, 0, 0) == (0.0, 0.0, 0.0)\n")
    done = subprocess.run([sys.executable, "-s", "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]

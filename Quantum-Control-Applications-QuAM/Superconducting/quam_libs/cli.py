"""``as-qualibrate``: run the ``qualibrate`` CLI with Python's UTF-8 mode on Windows.

qualibrate < 0.4.0 (qualibrate-core < 0.5.0) reads calibration node files with
``Path.read_text()`` and no encoding. On Windows with a non-UTF-8 system locale
(e.g. Korean cp949, Chinese cp950/cp936, Japanese cp932) this decodes the UTF-8
source with the locale code page, so a single non-ASCII character such as
``→`` or ``µ`` in any node makes the whole calibration library fail to load
with ``UnicodeDecodeError``.

UTF-8 mode makes Python use UTF-8 as the default text encoding, which avoids
the error. It is only read when the interpreter starts, so this launcher sets
``PYTHONUTF8=1`` and starts a new Python process that runs ``qualibrate``.
Processes that ``qualibrate`` starts inherit the variable as well.

Usage is the same as ``qualibrate``::

    as-qualibrate start
    as-qualibrate config --help

On macOS and Linux, or when ``PYTHONUTF8`` is already set, ``qualibrate`` runs
directly in this process.
"""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.metadata import entry_points


def _needs_utf8_relaunch() -> bool:
    # Respect an explicit PYTHONUTF8 value (including "0"), which also stops
    # the relaunched process from relaunching again.
    return sys.platform == "win32" and not sys.flags.utf8_mode and "PYTHONUTF8" not in os.environ


def _relaunch_with_utf8(args: list[str]) -> int:
    env = {**os.environ, "PYTHONUTF8": "1"}
    # "-c" rather than "-m" so that click shows "qualibrate" as the program name.
    code = "import sys; from quam_libs.cli import main; sys.exit(main())"
    proc = subprocess.Popen([sys.executable, "-c", code, *args], env=env)
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            # Ctrl+C also reaches the child, which shuts the server down;
            # keep waiting so its output is not cut off.
            continue


def _run_qualibrate() -> int:
    matches = entry_points(group="console_scripts", name="qualibrate")
    entry_point = next(iter(matches), None)
    if entry_point is None:
        print("as-qualibrate: 'qualibrate' is not installed in this environment.", file=sys.stderr)
        return 1
    sys.argv[0] = "qualibrate"
    result = entry_point.load()()
    return result if isinstance(result, int) else 0


def main() -> int:
    if _needs_utf8_relaunch():
        return _relaunch_with_utf8(sys.argv[1:])
    return _run_qualibrate()


if __name__ == "__main__":
    sys.exit(main())

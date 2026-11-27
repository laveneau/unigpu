"""Self-test of unigpu on every detected device.

Handy on iPad: open this file in Pythonista (or run ``python3 autotest.py``
in a-Shell or Code App) and execute it. Nothing to install: the neighbouring
``unigpu`` folder is used directly.

    python autotest.py            # every device
    python autotest.py metal      # a single device
"""

import sys

from unigpu import detect, selftest

if __name__ == "__main__":
    detect()
    sys.exit(selftest.main(sys.argv[1:] or ["all"]))

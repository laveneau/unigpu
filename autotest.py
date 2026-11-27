"""Self-test of unigpu on every detected device.

Handy in a copy of the repository: nothing to install, the neighbouring
``unigpu`` folder is used directly. Once unigpu is installed with pip,
``python -m unigpu.selftest all`` does the same.

    python autotest.py            # every device
    python autotest.py metal      # a single device
"""

import sys

from unigpu import detect, selftest

if __name__ == "__main__":
    detect()
    sys.exit(selftest.main(sys.argv[1:] or ["all"]))

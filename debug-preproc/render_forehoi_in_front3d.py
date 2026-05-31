#!/usr/bin/env python3
import blenderproc as bproc  # noqa: F401

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from render_forehoi_in_front3d_impl import main


if __name__ == "__main__":
    main()

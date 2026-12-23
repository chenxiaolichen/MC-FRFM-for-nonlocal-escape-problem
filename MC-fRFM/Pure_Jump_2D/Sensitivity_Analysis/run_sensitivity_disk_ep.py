# -*- coding: utf-8 -*-
"""EP entry point. Shared settings and runner reside in run_sensitivity_disk_mfet.py.
Keep both scripts in the same folder as the original solver modules.
"""
from run_sensitivity_disk_mfet import main

if __name__ == '__main__':
    raise SystemExit(main('ep'))

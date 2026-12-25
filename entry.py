"""
Точка входа исполняемого файла aimedica-ann.

Запускает командную строку: `aimedica-ann train|predict|info|convert|gui`.
"""

import os
import sys

if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        sys.path.insert(0, sys._MEIPASS)  # тип: ignore[attr-defined]
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    from aimedica_ann.cli.main import main

    sys.exit(main())

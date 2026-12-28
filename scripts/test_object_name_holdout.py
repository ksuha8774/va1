"""Совместимая команда оценки OBJECT_NAME в активной области."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_ner_specific import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--entity", "OBJECT_NAME"]
    sys.exit(main())

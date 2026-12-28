import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from scripts.train_ner_specific import train_prepared_entity


def main():
    train_prepared_entity("OBJECT_NAME")


if __name__ == "__main__":
    main()

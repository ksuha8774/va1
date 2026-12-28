import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from infrastructure.ml.transformers_adapters import PerEntityBertExtractor
from infrastructure.object_catalog import get_object_type
from scripts.ner_evaluation_inputs import NerEvaluationInputs


def main():
    path, slot, _ = NerEvaluationInputs(PROJECT_ROOT).model("OBJECT_NAME")
    extractor = PerEntityBertExtractor(None, model_dirs={"OBJECT_NAME": path})

    queries = [
        "Покажи байкальскую нерпу",
        "Расскажи про байкальскую нерпу",
        "Что известно про байкальскую нерпу",
    ]

    for text in queries:
        print("=" * 60)
        print("Запрос:", text)

        result = extractor.extract(
            text,
            slot
        )

        if not result:
            print("OBJECT_NAME: не найден")
            print("OBJECT_TYPE: не определён")
            continue

        object_name = result[0].raw_text.strip()

        object_type = get_object_type(
            object_name
        )

        print("OBJECT_NAME:", object_name)
        print("OBJECT_TYPE:", object_type)


if __name__ == "__main__":
    main()
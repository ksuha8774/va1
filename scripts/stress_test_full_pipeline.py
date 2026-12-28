import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from infrastructure.active_domain import active_profile
from infrastructure.schema_analysis import SchemaAnalysis


def normalize(text):
    if text is None:
        return ""

    return (
        str(text)
        .strip()
        .casefold()
        .replace("ё", "е")
    )


def slot_matches(slot, acceptable_values):
    """
    Считаем слот правильным, если ожидаемое значение
    совпало либо с text_value, либо с raw_text.

    acceptable_values может содержать несколько словоформ.
    """

    actual_text = normalize(slot.text_value)
    actual_raw = normalize(slot.raw_text)

    expected = {
        normalize(value)
        for value in acceptable_values
    }

    return (
        actual_text in expected
        or actual_raw in expected
    )


def check_result(result, expected_class, expected_slots):
    errors = []

    # --------------------------------------------------------
    # Проверка Frame
    # --------------------------------------------------------

    actual_class = (
        result.category.name
        if result.category
        else None
    )

    if actual_class != expected_class:
        errors.append(
            f"CLASS: ожидалось {expected_class}, "
            f"получено {actual_class}"
        )

    # --------------------------------------------------------
    # Группируем полученные slots
    # --------------------------------------------------------

    actual_slots = {}

    for slot in result.specific_slots:
        entity_name = slot.description.entity.name

        actual_slots.setdefault(
            entity_name,
            []
        ).append(slot)

    # --------------------------------------------------------
    # Проверяем ожидаемые slots
    # --------------------------------------------------------

    for entity_name, acceptable_values in expected_slots.items():

        if entity_name not in actual_slots:
            errors.append(
                f"{entity_name}: слот отсутствует"
            )
            continue

        candidates = actual_slots[entity_name]

        correct = any(
            slot_matches(slot, acceptable_values)
            for slot in candidates
        )

        if not correct:
            received = [
                (
                    slot.text_value,
                    slot.raw_text
                )
                for slot in candidates
            ]

            errors.append(
                f"{entity_name}: ожидалось одно из "
                f"{acceptable_values}, получено {received}"
            )

    return errors


def print_slots(result):
    for slot in result.specific_slots:
        print(
            f"    {slot.description.entity.name}: "
            f"text_value={slot.text_value!r}, "
            f"raw_text={slot.raw_text!r}, "
            f"score={slot.score:.4f}"
        )


# ============================================================
# Main
# ============================================================

def main():

    engine = SchemaAnalysis(active_profile(PROJECT_ROOT, "project"))
    bert_pipeline = engine.case("2")
    cross_pipeline = engine.case("ce")

    tests = [

        # =========================================================
        # О1 — текстовая информация о конкретном объекте
        # =========================================================

        {
            "text": "Что можешь рассказать о голомянке малой?",
            "expected_frame": "О1",
            "expected_slots": {
                "OBJECT_NAME": [
                    "голомянка малая",
                    "голомянке малой",
                ],
                "MODALITY": [
                    "текст",
                ],
                "OBJECT_TYPE": [
                    "fauna",
                    "фауна",
                ],
            },
        },

        {
            "text": "Интересует байкальский омуль, что о нём известно?",
            "expected_frame": "О1",
            "expected_slots": {
                "OBJECT_NAME": [
                    "байкальский омуль",
                ],
                "MODALITY": [
                    "текст",
                ],
                "OBJECT_TYPE": [
                    "fauna",
                    "фауна",
                ],
            },
        },

        {
            "text": "Рододендрон мелколистный — расскажи про него",
            "expected_frame": "О1",
            "expected_slots": {
                "OBJECT_NAME": [
                    "рододендрон мелколистный",
                ],
                "MODALITY": [
                    "текст",
                ],
                "OBJECT_TYPE": [
                    "flora",
                    "флора",
                ],
            },
        },

        {
            "text": "Есть какая-нибудь информация про сибирский кедр?",
            "expected_frame": "О1",
            "expected_slots": {
                "OBJECT_NAME": [
                    "сибирский кедр",
                ],
                "MODALITY": [
                    "текст",
                ],
                "OBJECT_TYPE": [
                    "flora",
                    "флора",
                ],
            },
        },


        # =========================================================
        # О3 — изображение конкретного объекта + сезон
        # =========================================================

        {
            "text": "Как выглядит голомянка большая зимой?",
            "expected_frame": "О3",
            "expected_slots": {
                "OBJECT_NAME": [
                    "голомянка большая",
                ],
                "MODALITY": [
                    "изображение",
                ],
                "FEATURE": [
                    "зима",
                    "зимой",
                ],
                "OBJECT_TYPE": [
                    "fauna",
                    "фауна",
                ],
            },
        },

        {
            "text": "Байкальского омуля летом покажи на фото",
            "expected_frame": "О3",
            "expected_slots": {
                "OBJECT_NAME": [
                    "байкальский омуль",
                    "байкальского омуля",
                ],
                "MODALITY": [
                    "изображение",
                ],
                "FEATURE": [
                    "лето",
                    "летом",
                ],
                "OBJECT_TYPE": [
                    "fauna",
                    "фауна",
                ],
            },
        },

        {
            "text": "Есть фотография рододендрона мелколистного весной?",
            "expected_frame": "О3",
            "expected_slots": {
                "OBJECT_NAME": [
                    "рододендрон мелколистный",
                    "рододендрона мелколистного",
                ],
                "MODALITY": [
                    "изображение",
                ],
                "FEATURE": [
                    "весна",
                    "весной",
                ],
                "OBJECT_TYPE": [
                    "flora",
                    "флора",
                ],
            },
        },

        {
            "text": "Осенью хочу посмотреть, как выглядит сибирский кедр",
            "expected_frame": "О3",
            "expected_slots": {
                "OBJECT_NAME": [
                    "сибирский кедр",
                ],
                "MODALITY": [
                    "изображение",
                ],
                "FEATURE": [
                    "осень",
                    "осенью",
                ],
                "OBJECT_TYPE": [
                    "flora",
                    "флора",
                ],
            },
        },


        # =========================================================
        # О5 — конкретный объект рядом с местом
        # =========================================================

        {
            "text": "Где искать байкальскую нерпу возле Ангарска?",
            "expected_frame": "О5",
            "expected_slots": {
                "OBJECT_NAME": [
                    "байкальская нерпа",
                    "байкальскую нерпу",
                ],
                "MODALITY": [
                    "гео",
                ],
                "LOCATION": [
                    "Ангарск",
                    "Ангарска",
                    "Ангарске",
                ],
                "OBJECT_TYPE": [
                    "fauna",
                    "фауна",
                ],
            },
        },

        {
            "text": "Рядом с Братском где встречается байкальский омуль?",
            "expected_frame": "О5",
            "expected_slots": {
                "OBJECT_NAME": [
                    "байкальский омуль",
                ],
                "MODALITY": [
                    "гео",
                ],
                "LOCATION": [
                    "Братск",
                    "Братском",
                    "Братске",
                ],
                "OBJECT_TYPE": [
                    "fauna",
                    "фауна",
                ],
            },
        },

        {
            "text": "Покажи на карте голомянку малую около Северобайкальска",
            "expected_frame": "О5",
            "expected_slots": {
                "OBJECT_NAME": [
                    "голомянка малая",
                    "голомянку малую",
                ],
                "MODALITY": [
                    "гео",
                ],
                "LOCATION": [
                    "Северобайкальск",
                    "Северобайкальска",
                    "Северобайкальске",
                ],
                "OBJECT_TYPE": [
                    "fauna",
                    "фауна",
                ],
            },
        },

        {
            "text": "Байкальская нерпа у Иркутска — где её можно встретить?",
            "expected_frame": "О5",
            "expected_slots": {
                "OBJECT_NAME": [
                    "байкальская нерпа",
                ],
                "MODALITY": [
                    "гео",
                ],
                "LOCATION": [
                    "Иркутск",
                    "Иркутска",
                    "Иркутске",
                ],
                "OBJECT_TYPE": [
                    "fauna",
                    "фауна",
                ],
            },
        },


        # =========================================================
        # О12 — флора/фауна в заданном месте
        # =========================================================

        {
            "text": "Что из животных водится в Братске?",
            "expected_frame": "О12",
            "expected_slots": {
                "OBJECT_TYPE": [
                    "fauna",
                    "фауна",
                ],
                "LOCATION": [
                    "Братск",
                    "Братске",
                    "Братском",
                ],
            },
        },

        {
            "text": "Какие растения можно встретить в Ангарске?",
            "expected_frame": "О12",
            "expected_slots": {
                "OBJECT_TYPE": [
                    "flora",
                    "флора",
                ],
                "LOCATION": [
                    "Ангарск",
                    "Ангарске",
                    "Ангарска",
                ],
            },
        },

        {
            "text": "Что из флоры есть в Северобайкальске?",
            "expected_frame": "О12",
            "expected_slots": {
                "OBJECT_TYPE": [
                    "flora",
                    "флора",
                ],
                "LOCATION": [
                    "Северобайкальск",
                    "Северобайкальске",
                    "Северобайкальска",
                ],
            },
        },

        {
            "text": "Какая фауна встречается в Иркутске?",
            "expected_frame": "О12",
            "expected_slots": {
                "OBJECT_TYPE": [
                    "fauna",
                    "фауна",
                ],
                "LOCATION": [
                    "Иркутск",
                    "Иркутске",
                    "Иркутска",
                ],
            },
        },
    ]

    # ========================================================
    # Запуск
    # ========================================================

    pipelines = {
        "BERT": bert_pipeline,
        "CrossEncoder": cross_pipeline,
    }

    statistics = {
        name: {
            "total": 0,
            "full_correct": 0,
            "class_errors": 0,
            "slot_errors": 0,
        }
        for name in pipelines
    }

    for pipeline_name, pipeline in pipelines.items():

        print("\n")
        print("=" * 100)
        print(
            f"FULL PIPELINE STRESS TEST: {pipeline_name}"
        )
        print("=" * 100)

        for i, test in enumerate(tests, 1):

            statistics[pipeline_name]["total"] += 1

            text = test["text"]

            result = pipeline.execute(text)

            errors = check_result(
                result=result,
                expected_class=test["expected_frame"],
                expected_slots=test["expected_slots"],
            )

            print("-" * 100)
            print(f"{i}. {text}")
            print(
                f"Ожидался Frame: {test['expected_frame']}"
            )

            actual_class = (
                result.category.name
                if result.category
                else None
            )

            print(
                f"Получен Frame: {actual_class}"
            )

            print("Слоты:")
            print_slots(result)

            if not errors:
                statistics[pipeline_name][
                    "full_correct"
                ] += 1

                print("РЕЗУЛЬТАТ: OK")

            else:
                print("РЕЗУЛЬТАТ: ERROR")

                for error in errors:
                    print("   ->", error)

                    if error.startswith("CLASS"):
                        statistics[pipeline_name][
                            "class_errors"
                        ] += 1
                    else:
                        statistics[pipeline_name][
                            "slot_errors"
                        ] += 1

    # ========================================================
    # Итоги
    # ========================================================

    print("\n")
    print("=" * 100)
    print("ИТОГИ FULL PIPELINE")
    print("=" * 100)

    for pipeline_name, stats in statistics.items():

        total = stats["total"]
        correct = stats["full_correct"]

        accuracy = (
            correct / total
            if total
            else 0
        )

        print()
        print(pipeline_name)
        print(
            f"Полностью корректных запросов: "
            f"{correct}/{total} "
            f"= {accuracy:.2%}"
        )

        print(
            f"Ошибок классификации: "
            f"{stats['class_errors']}"
        )

        print(
            f"Ошибок слотов: "
            f"{stats['slot_errors']}"
        )


if __name__ == "__main__":
    main()
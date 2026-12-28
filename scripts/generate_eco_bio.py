"""JSON ЭкоАссистента → frame/category/entity → BIO для обучения NER."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        from application.eco_datasets import generate_eco_bio
        print("Читаю JSON ЭкоАссистента…", flush=True)
        result = generate_eco_bio(args.input, args.output)
        print(f"Готово: {result['records']} фраз. BIO-разметка сохранена в {args.output}", flush=True)
        print(json.dumps(result["counts"], ensure_ascii=False), flush=True)
    except (ValueError, OSError, KeyError) as exc:
        print(f"Ошибка BIO-разметки: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

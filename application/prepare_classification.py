"""Подготовка двух видов классификационной разметки из существующего ISchemaRepository."""
from application.interfaces import ISchemaRepository


class PrepareFrameClassificationUseCase:
    def __init__(self, schema: ISchemaRepository):
        self.schema = schema

    @staticmethod
    def phrase_key(text):
        return " ".join(text.casefold().replace("ё", "е").split())

    def execute(self, kind, *, phrase_groups=None):
        if kind not in {"classifier", "cross_encoder"}:
            raise ValueError("Выберите BERT-классификатор или Cross-Encoder")
        frames = list(self.schema.get_schema().values())
        phrase_groups = phrase_groups or {}
        rows, seen = [], {}
        for frame in frames:
            for text in frame.category.phrases:
                text = text.strip()
                key = self.phrase_key(text)
                if key in seen:
                    if seen[key] != frame.category.name:
                        raise ValueError(f"Фраза отнесена к разным категориям: {text}")
                    continue
                seen[key] = frame.category.name
                row = {"text": text, "class": frame.category.name}
                if text in phrase_groups:
                    row["group_id"] = phrase_groups[text]
                rows.append(row)
        if not rows:
            raise ValueError("В schema.py нет обучающих фраз")
        if kind == "classifier":
            return rows
        if len(frames) < 2:
            raise ValueError("Для Cross-Encoder нужны хотя бы два фрейма с разными описаниями")
        descriptions = [frame.category.description.strip() for frame in frames]
        if any(not text for text in descriptions) or len({self.phrase_key(text) for text in descriptions}) != len(descriptions):
            raise ValueError("Для Cross-Encoder у каждого фрейма нужно непустое уникальное Category.description")
        return [{"query":row["text"], "candidate":frame.category.description.strip(),
                 "category":row["class"], "candidate_category":frame.category.name,
                 "label":int(row["class"] == frame.category.name),
                 **({"group_id": row["group_id"]} if "group_id" in row else {})}
                for row in rows for frame in frames]

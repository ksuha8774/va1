"""Список фраз, исключённых из готового BIO, из сохранённого отчёта любого запуска."""
import csv
import io


REASONS = (
    ("unmatched_words", "Не найдены в словарях"),
    ("ambiguities", "Неоднозначные сущности"),
    ("overlaps", "Пересекающиеся выделения"),
    ("outside_frame_rules", "Несоответствие правилам фрейма"),
    ("conflicting_categories", "Противоречащие категории"),
    ("reference_mismatches", "Расхождение с контрольной разметкой"),
    ("context_conflicts", "Контекстный разбор расходится со словарём"),
    ("semantic_suggestions", "Возможные синонимы требуют проверки"),
)

ENTITY_REASONS = {
    "no_evidence": "Недостаточно данных",
    "boundary_conflict": "Неоднозначные границы",
    "single_value_conflict": "Найдено несколько разных значений одиночного слота",
    "outside_frame_rules": "Значение не разрешено фреймом",
    "invalid_token_boundaries": "Регулярное выражение выделило часть токена",
    "reference_mismatch": "Расхождение с контрольной разметкой",
    "exclusive_entity_overlap": "Пересечение взаимоисключающих типов",
}


def excluded_records(report):
    result = []
    for record in report["records"]:
        if report.get("report_version", 1) >= 2:
            review = record.get("review_entities", [])
            if not review:
                continue
            codes, reasons = [], []
            for name in review:
                entity = record["entity_results"][name]
                entity_codes = entity["reasons"]
                codes.extend(entity_codes)
                reasons.append(f"{name}: " + ", ".join(ENTITY_REASONS.get(code, code) for code in entity_codes))
            if record["included_entities"]:
                reasons.append("Сохранена для: " + ", ".join(record["included_entities"]))
            result.append({"category": record["category"], "text": record["text"],
                           "reason_codes": list(dict.fromkeys(codes)), "reasons": reasons})
            continue
        if not record.get("needs_review", record.get("status") == "needs_review"):
            continue
        reasons, codes = [], []
        for key, title in REASONS:
            items = record.get(key, [])
            if not items:
                continue
            codes.append(key)
            if key == "semantic_suggestions":
                details = []
                for item in items:
                    options = " / ".join(f"{option['value']} [{option['entity']}, близость {option['similarity']:.2f}]" for option in item.get("alternatives", []))
                    details.append(f"{item['text']} → {options}")
            elif key == "conflicting_categories":
                details = items
            else:
                details = [item.get("text", item.get("entity", "неизвестный фрагмент")) for item in items]
            reasons.append(title + ": " + ", ".join(dict.fromkeys(details)))
        if not reasons:
            codes.append("unspecified_review")
            reasons.append("Требуется проверка; причина не указана в сохранённом отчёте")
        result.append({"category": record.get("category", record.get("class", "")), "text": record["text"],
                       "reason_codes": codes, "reasons": reasons})
    return result


def export_excluded(report, format):
    rows = excluded_records(report)
    if format == "csv":
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer, delimiter=";", quoting=csv.QUOTE_ALL)
        writer.writerow(["Категория", "Фраза", "Причины исключения"])
        for row in rows:
            writer.writerow([row["category"], row["text"], " | ".join(row["reasons"])])
        return buffer.getvalue().encode("utf-8-sig")
    if format == "txt":
        heading = ("Фразы, требующие проверки по отдельным сущностям" if report.get("report_version", 1) >= 2
                   else "Фразы, не вошедшие в готовый BIO-набор")
        lines = [f"{heading}: {len(rows)}", ""]
        for index, row in enumerate(rows, 1):
            lines += [f"{index}. [{row['category']}] {row['text']}", "Причины: " + " | ".join(row["reasons"]), ""]
        return "\n".join(lines).encode("utf-8")
    raise ValueError("Формат выгрузки: csv или txt")

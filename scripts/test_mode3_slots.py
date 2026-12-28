# scripts/test_mode3_slots.py
#
# Тестирует извлечение слотов в режиме 3 (Per-Entity BERT).
# Для каждого фрейма из CLASS_SCHEMA прогоняет набор тикетов
# и проверяет что нужные слоты найдены и нормализованы правильно.
#
# Запуск:
#   python scripts/test_mode3_slots.py
#   python scripts/test_mode3_slots.py --frame "Документ не проводится"
#   python scripts/test_mode3_slots.py --verbose   # показывать все слоты включая верные

import os
import sys
import argparse
from typing import List, Dict, Optional
from dataclasses import dataclass, field

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)


# ─────────────────────────────────────────────────
# Тест-кейсы: (текст тикета, {слот: ожидаемое_значение})
# Ожидаемое значение — каноническое EntityValue.value
# None означает "слот должен остаться пустым"
# ─────────────────────────────────────────────────

TEST_CASES: List[Dict] = [

    # ── В отчете данные задваиваются или некорректны ──────────────────────
    {
        "frame": "В отчете данные задваиваются или некорректны",
        "text":  "В ОСВ задваиваются данные по поступлениям за январь — одна накладная показывается дважды",
        "slots": {"REPORT_OBJECT": "ОСВ", "ERROR_TYPE": "задвоение", "PERIOD": "январь"},
    },
    {
        "frame": "В отчете данные задваиваются или некорректны",
        "text":  "Отчет по продажам за прошлый период показывает некорректные данные, дублируются строки",
        "slots": {"REPORT_OBJECT": "отчет по продажам", "PERIOD": "прошлый период", "DUPLICATE_OBJECT": "дублируются строки"},
    },
    {
        "frame": "В отчете данные задваиваются или некорректны",
        "text":  "Управленческий баланс за февраль зависает при формировании, не могу открыть",
        "slots": {"PERIOD": "февраль", "ERROR_TYPE": "зависание"},
    },

    # ── Документ не проводится из-за системного контроля ─────────────────
    {
        "frame": "Документ не проводится из-за системного контроля",
        "text":  "Не могу провести счет-фактуру, пишет «Сработал системный контроль»",
        "slots": {"ACTION": "провести", "DOCUMENT": "счет-фактура", "ERROR_MSG": "Сработал системный контроль"},
    },
    {
        "frame": "Документ не проводится из-за системного контроля",
        "text":  "При проведении накладной выскакивает контроль по заказу, хотя всё заполнено",
        "slots": {"ACTION": "провести", "DOCUMENT": "накладная", "CONTROL_TYPE": "контроль по заказу"},
    },
    {
        "frame": "Документ не проводится из-за системного контроля",
        "text":  "Пытаюсь записать акт, система говорит что сумма не совпадает с основанием",
        "slots": {"ACTION": "записать", "DOCUMENT": "акт", "ERROR_MSG": "Сумма не совпадает с основанием"},
    },

    # ── Документы за прошлые периоды не проводятся ───────────────────────
    {
        "frame": "Документы за прошлые периоды не проводятся",
        "text":  "Не проводится поступление за март, период закрыт что ли?",
        "slots": {"ACTION": "провести", "DOCUMENT": "поступление", "PERIOD": "март"},
    },
    {
        "frame": "Документы за прошлые периоды не проводятся",
        "text":  "Бухгалтер не может провести счет-фактуру за прошлый период, выдает ошибку",
        "slots": {"ACTION": "провести", "DOCUMENT": "счет-фактура", "PERIOD": "прошлый период"},
    },

    # ── Документы почты России не проводятся массово ─────────────────────
    {
        "frame": "Документы почты России не проводятся массово",
        "text":  "Не могу провести накладные почты, их около 100 документов и все зависли",
        "slots": {"ACTION": "провести", "DOCUMENT": "накладная", "QUANTITY": "100 документов"},
    },
    {
        "frame": "Документы почты России не проводятся массово",
        "text":  "Массово не проводятся поступления по трек-номерам, около 50 трек-номеров не идут",
        "slots": {"ACTION": "провести", "QUANTITY": "50 трек-номеров"},
    },

    # ── Заказ основной проходит, связанный заказ не найден ────────────────
    {
        "frame": "Заказ основной проходит, связанный заказ не найден",
        "text":  "Основной заказ провёлся, но связанный заказ на доставку не найден в системе",
        "slots": {"ORDER_MAIN": "основной заказ", "ORDER_LINKED": "заказ на доставку"},
    },
    {
        "frame": "Заказ основной проходит, связанный заказ не найден",
        "text":  "Проводим накладную на основании заказа покупателя, основная часть прошла, доп. заказ не нашёлся",
        "slots": {"DOCUMENT": "накладная", "ORDER_LINKED": "доп. заказ"},
    },

    # ── Запрос на доработку интерфейса ───────────────────────────────────
    {
        "frame": "Запрос на доработку интерфейса (добавить столбец/галочку)",
        "text":  "Хотим добавить быстрый фильтр в шапке документа, чтобы не открывать каждый документ",
        "slots": {"FEATURE_REQUEST": "быстрый фильтр", "UI_LOCATION": "в шапке", "PURPOSE": "чтобы не открывать каждый документ"},
    },
    {
        "frame": "Запрос на доработку интерфейса (добавить столбец/галочку)",
        "text":  "Добавьте галочку в табличной части для выделения нескольких заявок сразу",
        "slots": {"FEATURE_REQUEST": "галочку", "UI_LOCATION": "в табличной части", "PURPOSE": "выделить сразу несколько заявок"},
    },
    {
        "frame": "Запрос на доработку интерфейса (добавить столбец/галочку)",
        "text":  "Нужна кнопка Экспорт в Excel в форме отчёта чтобы быстро отправлять данные",
        "slots": {"FEATURE_REQUEST": "кнопку Экспорт в Excel", "UI_LOCATION": "в форме", "PURPOSE": "чтобы быстро отправлять"},
    },

    # ── Изменение суммы в отклонении блокирует приобретение ──────────────
    {
        "frame": "Изменение суммы в отклонении блокирует приобретение",
        "text":  "После изменения суммы в заказе покупателя не могу провести приобретение",
        "slots": {"ACTION": "провести", "DOCUMENT_SOURCE": "заказ покупателя", "DOCUMENT_TARGET": "приобретение"},
    },
    {
        "frame": "После изменения суммы отклонения не проходит следующий документ",
        "text":  "Изменили сумму в счёте на оплату и теперь не проводится платежное поручение",
        "slots": {"DOCUMENT_SOURCE": "счет на оплату", "DOCUMENT_TARGET": "платежное поручение"},
    },

    # ── Комиссионный отчет содержит дубли ────────────────────────────────
    {
        "frame": "Комиссионный отчет содержит дубли и некорректные данные",
        "text":  "Комиссионный отчет задваивает одного и того же клиента в нескольких строках",
        "slots": {"REPORT_OBJECT": "комиссионный отчет", "DUPLICATE_OBJECT": "один и тот же клиент"},
    },
    {
        "frame": "Комиссионный отчет содержит дубли и некорректные данные",
        "text":  "В комиссионном отчёте задвоение — одни и те же строки дублируются",
        "slots": {"REPORT_OBJECT": "комиссионный отчет", "ERROR_TYPE": "задвоение", "DUPLICATE_OBJECT": "дублируются строки"},
    },

    # ── Контроль по заказу блокирует проведение поступления ──────────────
    {
        "frame": "Контроль по заказу блокирует проведение поступления",
        "text":  "Контроль по заказу не даёт провести поступление на основании заказа поставщику",
        "slots": {"CONTROL_TYPE": "контроль по заказу", "DOCUMENT_TARGET": "поступление", "ORDER_REF": "на основании заказа поставщику"},
    },
    {
        "frame": "Контроль по заказу блокирует проведение поступления",
        "text":  "Не могу провести реализацию, контроль отгрузки блокирует по заказу клиенту",
        "slots": {"CONTROL_TYPE": "контроль отгрузки", "DOCUMENT_TARGET": "реализация", "ORDER_REF": "заказу клиенту"},
    },

    # ── Не выбираются нужные периоды/месяцы ──────────────────────────────
    {
        "frame": "Не выбираются нужные периоды/месяцы",
        "text":  "Не могу выбрать январь в списке периодов",
        "slots": {"ACTION": "выбрать", "PERIOD": "январь", "UI_ELEMENT": "список"},
    },
    {
        "frame": "Не выбираются нужные периоды/месяцы",
        "text":  "В фильтре не выбирается февраль, кнопка не реагирует",
        "slots": {"PERIOD": "февраль", "UI_ELEMENT": "фильтр"},
    },
    {
        "frame": "Не выбираются нужные периоды/месяцы",
        "text":  "Не могу выбрать прошлый период в выпадающем списке",
        "slots": {"ACTION": "выбрать", "PERIOD": "прошлый период", "UI_ELEMENT": "список"},
    },

    # ── Не записывается после изменения реквизита ────────────────────────
    {
        "frame": "Не записывается после изменения реквизита",
        "text":  "После изменения ИНН контрагента накладная не записывается",
        "slots": {"ACTION": "записать", "REQUISITE": "ИНН", "DOCUMENT": "накладная"},
    },
    {
        "frame": "Не записывается после изменения реквизита",
        "text":  "Изменил КПП в счёте и не могу сохранить документ",
        "slots": {"ACTION": "записать", "REQUISITE": "КПП"},
    },

    # ── Не заполняются этапы графика оплаты ──────────────────────────────
    {
        "frame": "Не заполняются этапы графика оплаты",
        "text":  "В счёте на оплату не заполняется график оплаты автоматически",
        "slots": {"ACTION": "заполнить", "PAYMENT_OBJECT": "график оплаты"},
    },
    {
        "frame": "Не заполняются этапы графика оплаты",
        "text":  "В реализации не появляются этапы оплаты, хотя договор с рассрочкой",
        "slots": {"DOCUMENT": "реализация", "PAYMENT_OBJECT": "этап оплаты"},
    },

    # ── Не меняется статус ────────────────────────────────────────────────
    {
        "frame": "Не меняется статус утвержден/не утвержден",
        "text":  "Документ не переходит из статуса «не согласован» в «согласован»",
        "slots": {"STATUS_FROM": "не согласован", "STATUS_TO": "согласован"},
    },
    {
        "frame": "Не меняется статус утвержден/не утвержден",
        "text":  "Счёт на согласовании, но при нажатии кнопки статус остаётся на согласовании, не меняется на согласован",
        "slots": {"STATUS_FROM": "на согласовании", "STATUS_TO": "согласован"},
    },

    # ── Отклонения в плане продаж/отчетах ────────────────────────────────
    {
        "frame": "Отклонения в плане продаж/отчетах",
        "text":  "В плане продаж огромные отклонения от факта, всё уходит в минус",
        "slots": {"REPORT_OBJECT": "план продаж", "DEVIATION_VALUE": "в минус"},
    },
    {
        "frame": "Отклонения в плане продаж/отчетах",
        "text":  "В отчёте по продажам отклонения показывают 20% по всем позициям",
        "slots": {"REPORT_OBJECT": "отчет по продажам", "DEVIATION_VALUE": "20%"},
    },

    # ── Переоценка УТ не дошла до кассы/фронта ───────────────────────────
    {
        "frame": "Переоценка УТ не дошла до кассы/фронта",
        "text":  "Сделали переоценку в УТ вчера, но на кассе цены не обновились",
        "slots": {"PRICE_OBJECT": "переоценка", "SYSTEM": "УТ", "DEVICE": "касса", "TIME_REF": "вчера"},
    },
    {
        "frame": "Цены на кассе не обновились после переоценки",
        "text":  "После обновления прайс-лист не дошёл до терминала",
        "slots": {"PRICE_OBJECT": "прайс-лист", "DEVICE": "терминал", "TIME_REF": "после обновления"},
    },

    # ── План продаж показывает некорректные отклонения ────────────────────
    {
        "frame": "План продаж показывает некорректные отклонения",
        "text":  "План продаж задваивает плановые суммы, в отчёте задвоение данных",
        "slots": {"REPORT_OBJECT": "план продаж", "DEVIATION_VALUE": "задваивает плановые суммы", "ERROR_TYPE": "задвоение"},
    },

    # ── Физическое лицо не записывается после очистки реквизита ──────────
    {
        "frame": "Физическое лицо не записывается после очистки реквизита",
        "text":  "Физическое лицо не сохраняется после очистки поля ОГРН",
        "slots": {"ACTION": "записать", "PERSON_OBJECT": "физическое лицо", "REQUISITE": "ОГРН"},
    },
    {
        "frame": "Физическое лицо не записывается после очистки реквизита",
        "text":  "Контрагент-физлицо не записывается когда убираешь адрес",
        "slots": {"ACTION": "записать", "PERSON_OBJECT": "контрагент", "REQUISITE": "адрес"},
    },

    # ── Штрихкоды заказов/услуг не бьются на кассе ───────────────────────
    {
        "frame": "Штрихкоды заказов/услуг не бьются на кассе",
        "text":  "На кассе не читается штрихкод товара, сканер выдаёт ошибку",
        "slots": {"BARCODE_OBJECT": "штрихкод", "DEVICE": "касса", "ERROR_MSG": "Штрихкод не найден"},
    },
    {
        "frame": "Штрихкоды заказов/услуг не бьются на кассе",
        "text":  "QR-код не сканируется на терминале, код товара не найден в базе",
        "slots": {"BARCODE_OBJECT": "QR-код", "DEVICE": "терминал", "ERROR_MSG": "Товар не найден в базе"},
    },
]


# ─────────────────────────────────────────────────
# Скрипт тестирования
# ─────────────────────────────────────────────────

@dataclass
class SlotResult:
    entity:   str
    expected: str
    got:      Optional[str]
    score:    float

    @property
    def ok(self) -> bool:
        if self.got is None:
            return False
        return self.got.lower() == self.expected.lower()

    @property
    def partial(self) -> bool:
        """Нашли что-то, но не то значение."""
        return self.got is not None and not self.ok


@dataclass
class TestResult:
    frame:    str
    text:     str
    slots:    List[SlotResult] = field(default_factory=list)
    missed:   List[str]       = field(default_factory=list)   # слоты которые вообще не нашлись

    @property
    def passed(self) -> bool:
        return all(s.ok for s in self.slots)

    @property
    def f1(self) -> float:
        if not self.slots:
            return 1.0
        ok = sum(1 for s in self.slots if s.ok)
        return ok / len(self.slots)


def run_tests(
    extractor,
    schema_repo,
    classifier,
    test_cases: List[Dict],
    frame_filter: Optional[str] = None,
    verbose: bool = False,
) -> List[TestResult]:
    from application.use_cases import AnalyzeTicketSchemaDrivenUseCase
    use_case = AnalyzeTicketSchemaDrivenUseCase(
        classifier=classifier,
        extractor=extractor,
        schema=schema_repo,
    )

    results = []
    for tc in test_cases:
        if frame_filter and frame_filter.lower() not in tc["frame"].lower():
            continue

        result = use_case.execute(tc["text"])
        found = {sv.description.entity.name: sv.text_value for sv in result.specific_slots}

        slot_results = []
        for entity_name, expected_value in tc["slots"].items():
            got = found.get(entity_name)
            slot_results.append(SlotResult(
                entity=entity_name,
                expected=expected_value,
                got=got,
                score=next((sv.score for sv in result.specific_slots
                            if sv.description.entity.name == entity_name), 0.0),
            ))

        results.append(TestResult(
            frame=tc["frame"],
            text=tc["text"],
            slots=slot_results,
        ))

    return results


def print_results(results: List[TestResult], verbose: bool = False):
    passed = sum(1 for r in results if r.passed)
    total  = len(results)
    avg_f1 = sum(r.f1 for r in results) / total if total else 0

    print(f"\n{'='*70}")
    print(f"РЕЗУЛЬТАТЫ: {passed}/{total} тестов прошли  |  Средний F1 слотов: {avg_f1:.3f}")
    print(f"{'='*70}\n")

    # Группируем по фреймам
    by_frame: Dict[str, List[TestResult]] = {}
    for r in results:
        by_frame.setdefault(r.frame, []).append(r)

    for frame_name, frame_results in by_frame.items():
        frame_passed = sum(1 for r in frame_results if r.passed)
        frame_total  = len(frame_results)
        status = "✓" if frame_passed == frame_total else "✗"
        print(f"[{status}] {frame_name}  ({frame_passed}/{frame_total})")

        for r in frame_results:
            if not r.passed or verbose:
                short_text = r.text[:65] + "..." if len(r.text) > 65 else r.text
                print(f"  Текст: \"{short_text}\"")
                for s in r.slots:
                    if s.ok:
                        if verbose:
                            print(f"    ✓ [{s.entity}] '{s.got}'  (conf: {s.score:.2f})")
                    elif s.got is None:
                        print(f"    ✗ [{s.entity}] НЕ НАЙДЕН  (ожидали '{s.expected}')")
                    else:
                        print(f"    ~ [{s.entity}] найдено '{s.got}', ожидали '{s.expected}'  (conf: {s.score:.2f})")
                print()

    # Сводка по сущностям
    print(f"\n{'─'*70}")
    print("СВОДКА ПО СУЩНОСТЯМ:")
    entity_stats: Dict[str, Dict] = {}
    for r in results:
        for s in r.slots:
            st = entity_stats.setdefault(s.entity, {"ok": 0, "total": 0})
            st["total"] += 1
            if s.ok:
                st["ok"] += 1

    for entity, st in sorted(entity_stats.items(), key=lambda x: x[1]["ok"]/x[1]["total"]):
        f1 = st["ok"] / st["total"]
        bar = "█" * int(f1 * 10) + "░" * (10 - int(f1 * 10))
        status = "✓" if f1 >= 0.75 else ("⚠" if f1 >= 0.5 else "✗")
        print(f"  {status} {entity:<22} {bar}  {st['ok']}/{st['total']}  ({f1:.0%})")
    print(f"{'─'*70}")


def main():
    parser = argparse.ArgumentParser(description="Тест слотов режима 3")
    parser.add_argument("--frame",   help="Фильтр по имени фрейма (подстрока)")
    parser.add_argument("--verbose", action="store_true", help="Показывать верные слоты тоже")
    args = parser.parse_args()

    from fastapi import HTTPException
    from scripts.ner_evaluation_inputs import NerEvaluationInputs
    try:
        inputs = NerEvaluationInputs(PROJECT_ROOT)
        if inputs.profile.id != "project" or not inputs.analysis.settings.NER_MODEL_DIRS:
            raise ValueError("Нужна активная область ЭкоАссистента (project) с совместимыми NER-весами")
        case = inputs.analysis.case("2")
    except (OSError, ValueError, HTTPException) as exc:
        parser.exit(2, f"Ошибка выбора весов: {exc.detail if isinstance(exc, HTTPException) else exc}\n")
    print("Набор scripts/test_mode3_slots.py::TEST_CASES")
    for task in inputs.analysis.settings.NER_MODEL_DIRS:
        _, _, provenance = inputs.model(task)
        print(f"{task} · запуск {provenance['run_id']} · {provenance['path']}")
    print("Классификатор:", inputs.status["model_paths"]["classifier"])

    print(f"Запуск {len(TEST_CASES)} тест-кейсов...\n")
    results = run_tests(
        extractor=case.extractor,
        schema_repo=inputs.analysis.schema,
        classifier=case.classifier,
        test_cases=TEST_CASES,
        frame_filter=args.frame,
        verbose=args.verbose,
    )

    print_results(results, verbose=args.verbose)


if __name__ == "__main__":
    main()

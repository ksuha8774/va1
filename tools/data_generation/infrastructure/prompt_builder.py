# tools/data_generation/infrastructure/prompt_builder.py
from tools.data_generation.application.interfaces import IPromptBuilder
from framework_domain.entity_types import GenerationRequirements, Entity


class DefaultPromptBuilder(IPromptBuilder):
    """Строит промпты из GenerationRequirements. Работает с Entity напрямую."""

    def build_tickets_prompt(self, n: int, requirements: GenerationRequirements) -> str:
        classes_str = "\n".join(f"- {c}" for c in requirements.classes)

        slots_lines = []
        for e in requirements.slots:
            if e.values:
                # Закрытый список — показываем точные допустимые значения
                values_str = ", ".join(ev.value for ev in e.values)
                slots_lines.append(f"- {e.name}: используй одно из [{values_str}]")
            else:
                # Свободный текст — описание
                desc = e.description[0].description if e.description else "свободный текст"
                slots_lines.append(f"- {e.name}: {desc} (свободный текст)")
        slots_str = "\n".join(slots_lines)

        return (
            f"Сгенерируй {n} тикетов, равномерно распределённых по классам.\n\n"
            f"Классы:\n{classes_str}\n\n"
            f"Справочник слотов (ключ: допустимые значения):\n{slots_str}"
        )

    def build_value_tickets_prompt(
        self,
        n: int,
        requirements: GenerationRequirements,
        entity,
        ev,
    ) -> str:
        """
        Строит промпт для генерации тикетов сфокусированных на одном EntityValue.
        Тикеты должны содержать данное значение или его синонимы в разных
        словоформах и контекстах — это ключевое для обучения BERT-per-entity.
        """
        classes_str = "\n".join(f"- {c}" for c in requirements.classes)

        # Все варианты написания значения
        all_variants = [ev.value] + ev.synonyms
        variants_str = ", ".join(f'"{v}"' for v in all_variants)

        # Остальные слоты как дополнительный контекст
        other_slots = [
            f"- {e.name}: {', '.join(v.value for v in e.values[:3])}"
            for e in requirements.slots
            if e.name != entity.name and e.values
        ]
        other_str = "\n".join(other_slots[:5]) if other_slots else "—"

        return (
            f"Сгенерируй {n} коротких тикетов поддержки 1С/WMS/CRM.\n\n"
            f"Требование: каждый тикет должен содержать слово или словосочетание "
            f"из следующего списка (в любой словоформе): {variants_str}\n\n"
            f"Слот для разметки: {entity.name} = \"{ev.value}\"\n"
            f"Поставь в поле slots: {{\"{ entity.name}\": \"{ev.value}\"}}\n\n"
            f"Классы — распредели тикеты РАВНОМЕРНО по всем классам, каждый класс используй примерно одинаково:\n{classes_str}\n\n"
            f"Дополнительные слоты для контекста (необязательно):\n{other_str}\n\n"
            f"Важно:\n"
            f"- Используй разные словоформы: именительный, родительный, винительный падежи\n"
            f"- Разные контексты: не удаётся провести, не могу выбрать, проблема с, не работает, ошибка при\n"
            f"- Разговорный стиль от лица сотрудника\n\n"
            f"Формат — строго JSON-массив:\n"
            f"[{{\"text\": \"...\", \"class\": \"...\", \"slots\": {{\"{ entity.name}\": \"{ev.value}\"}}}}]\n"
            f"Никакого лишнего текста — только JSON."
        )

    def build_synonyms_prompt(self, entity: Entity) -> str:
        values_str = "\n".join(f"- {ev.value}" for ev in entity.values)
        return (
            f"Для слота «{entity.name}» сгенерируй синонимы и варианты написания "
            f"для каждого из следующих значений.\n\n"
            f"Значения:\n{values_str}\n\n"
            f"Формат ответа — строго JSON:\n"
            f'{{"значение": ["синоним1", "синоним2"], ...}}\n'
            f"Никакого лишнего текста — только JSON."
        )

    def build_descriptions_prompt(self, entity: Entity) -> str:
        """
        Строит промпт для генерации InstructionDescription слота.
        Каждое описание — строка со значениями и синонимами через запятую,
        которую GLiNER получает как метку для zero-shot поиска в тексте.
        Пример хорошего описания: "счет-фактура, счет фактура, с/ф, сф, СФ"
        Пример плохого описания:  "Документы поставки товаров"
        """
        existing_vals = ", ".join(
            val
            for ev in entity.values
            for val in [ev.value] + ev.synonyms
        ) if entity.values else ""

        existing_desc = "; ".join(
            d.description for d in entity.description
        ) if entity.description else ""

        return (
            f"Ты помогаешь настроить zero-shot NER-модель GLiNER для системы техподдержки 1С/WMS/CRM.\n\n"
            f"Слот: {entity.name}\n"
            + (f"Существующие значения и синонимы: {existing_vals}\n" if existing_vals else "")
            + (f"Существующие метки GLiNER: {existing_desc}\n" if existing_desc else "")
            + f"\nЗадача: сгенерируй 1-3 строки-метки для GLiNER.\n"
            f"Каждая строка — это перечисление конкретных значений и их вариантов написания через запятую.\n"
            f"GLiNER будет искать эти точные слова и словоформы в тексте тикета.\n\n"
            f"Требования:\n"
            f"- Каждая строка содержит конкретные слова/фразы, а НЕ абстрактные описания\n"
            f"- Включай сокращения, аббревиатуры, разговорные варианты\n"
            f"- Разные строки покрывают разные смысловые группы значений слота\n"
            f"- На русском языке\n\n"
            f"Пример для слота DOCUMENT:\n"
            f'["счет-фактура, счет фактура, с/ф, сф, СФ", "накладная, накладн., ТОРГ-12", "акт, акт сверки"]\n\n'
            f"Формат ответа — строго JSON-массив строк:\n"
            f'["строка 1", "строка 2"]\n'
            f"Никакого лишнего текста — только JSON."
        )

    def build_cross_encoder_prompt(self, entity: Entity, n_per_value: int) -> str:
        """
        Строит промпт для генерации пар (query, candidate, label) для CrossEncoder.

        Для каждого EntityValue генерирует:
          - n_per_value позитивных пар (label=1): тикет содержит это значение
          - по одному негативному примеру (label=0) от каждого другого значения
        """
        values_str = "\n".join(
            f"- {ev.value} (синонимы: {', '.join(ev.synonyms) or 'нет'})"
            for ev in entity.values
        )
        example = (
            '{"query": "не могу провести накладную", '
            '"candidate": "накладная торговая ТОРГ-12", "label": 1}'
        )
        return (
            f"Ты генерируешь обучающие данные для модели ранжирования CrossEncoder.\n\n"
            f"Слот: {entity.name}\n"
            f"Значения слота:\n{values_str}\n\n"
            f"Задача: для каждого значения сгенерируй {n_per_value} коротких тикетов "
            f"(query) где это значение явно упоминается, и пометь label=1.\n"
            f"Затем для каждого тикета добавь по одному негативному примеру (label=0) — "
            f"тот же query, но candidate от другого значения этого же слота.\n\n"
            f"candidate — это строка из value + синонимы через пробел.\n\n"
            f"Формат — строго JSON-массив:\n"
            f"[{example}, ...]\n"
            f"Никакого лишнего текста — только JSON."
        )
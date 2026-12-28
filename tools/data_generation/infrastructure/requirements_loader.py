# tools/data_generation/infrastructure/requirements_loader.py
import json
from pathlib import Path
from tools.data_generation.application.interfaces import IRequirementsLoader
from framework_domain.entity_types import GenerationRequirements

SYSTEM_PROMPT_TICKETS = """\
Ты — генератор обучающих данных для системы поддержки 1С/CRM/WMS.
Пиши от лица сотрудника (бухгалтер, кладовщик, менеджер) — разговорный стиль,
1-3 предложения. В каждом тикете упоминай 2–4 слота из справочника.

Правила для поля slots:
- Ключ — точное имя слота из справочника (например DOCUMENT, ACTION)
- Значение — одно из допустимых значений слота (например счет-фактура, провести)
- Значение должно встречаться дословно в тексте тикета
- Используй только значения из справочника, не придумывай новые

Формат ответа — строго JSON-массив:
[
  {
    "text":  "текст тикета",
    "class": "точное название класса из списка",
    "slots": { "ИМЯ_СЛОТА": "точное_значение_из_справочника" }
  }
]
Никакого лишнего текста — только JSON.
"""

SYSTEM_PROMPT_SYNONYMS = """\
Ты — лингвист, помогающий расширить словарь синонимов для NLP-системы.
Генерируй разговорные, профессиональные и сокращённые варианты написания.
Формат ответа — строго JSON. Никакого лишнего текста.
"""


class DomainRequirementsLoader(IRequirementsLoader):
    """
    Собирает GenerationRequirements из:
      - domain/entities.py → слоты (Entity) — единственный источник истины
      - label_map.json     → классы
    slot_dictionary.json больше не нужен.
    """

    def __init__(
        self,
        label_map_path: Path,
        output_mode: str = "tickets",
        tickets_per_batch: int = 5,
        temperature: float = 0.85,
    ):
        self.label_map_path    = label_map_path
        self.output_mode       = output_mode
        self.tickets_per_batch = tickets_per_batch
        self.temperature       = temperature

    def load(self) -> GenerationRequirements:
        from infrastructure.schema_repository import InMemorySchemaRepository
        from infrastructure.system_factory import schema_slots
        slots = [slot.entity for slot in schema_slots(InMemorySchemaRepository())]

        with open(self.label_map_path, encoding="utf-8") as f:
            label_map = json.load(f)

        system_prompt = (
            SYSTEM_PROMPT_SYNONYMS
            if self.output_mode == "synonyms"
            else SYSTEM_PROMPT_TICKETS
        )

        return GenerationRequirements(
            classes=list(label_map.values()),
            slots=slots,
            system_prompt=system_prompt,
            tickets_per_batch=self.tickets_per_batch,
            temperature=self.temperature,
            output_mode=self.output_mode,
        )


# Обратная совместимость — JsonRequirementsLoader теперь алиас
JsonRequirementsLoader = DomainRequirementsLoader

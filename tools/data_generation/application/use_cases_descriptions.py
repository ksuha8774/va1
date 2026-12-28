# tools/data_generation/application/use_cases_descriptions.py
"""
GenerateSlotDescriptionsUseCase — генерирует текстовые описания слотов через LLM.
Эти описания используются в подсистеме классификации как метки для GLiNER
(поле Entity.description → InstructionDescription).
"""
import json
import re
from typing import List
from framework_domain.entity_types import GenerationRequirements, SlotDescriptionRecord, InstructionDescription
from tools.data_generation.application.interfaces import ILLMClient, IPromptBuilder, IDescriptionsRepository


class GenerateSlotDescriptionsUseCase:
    """
    Генерирует InstructionDescription для слотов через LLM.
    Результат совместим с Entity.description подсистемы классификации
    и используется GLiNER как метки для zero-shot извлечения.
    """

    def __init__(
        self,
        llm: ILLMClient,
        prompt_builder: IPromptBuilder,
        repository: "IDescriptionsRepository",
    ):
        self.llm            = llm
        self.prompt_builder = prompt_builder
        self.repository     = repository

    def execute(self, requirements: GenerationRequirements) -> List[SlotDescriptionRecord]:
        print(f"Генерация GLiNER-описаний для {len(requirements.slots)} слотов.")
        new_records: List[SlotDescriptionRecord] = []

        for entity in requirements.slots:
            print(f"  Слот: {entity.name}")
            try:
                user_prompt = self.prompt_builder.build_descriptions_prompt(entity)
                raw_text = self.llm.complete(
                    system_prompt=requirements.system_prompt,
                    user_prompt=user_prompt,
                    temperature=0.5,
                )
                descriptions = self._parse(raw_text)
            except Exception as e:
                print(f"  Ошибка LLM для {entity.name}: {e}. Пропуск.")
                continue

            new_records.append(SlotDescriptionRecord(
                slot_name=entity.name,
                descriptions=descriptions,
            ))
            print(f"  {entity.name}: {len(descriptions)} описание(й)")

        existing = self.repository.load()
        existing_by_slot = {r.slot_name: r for r in existing}
        for rec in new_records:
            existing_by_slot[rec.slot_name] = rec

        merged = list(existing_by_slot.values())
        self.repository.save(merged)
        print(f"Описаний сохранено: {len(merged)} слотов.")
        return new_records

    def _parse(self, raw: str) -> List[InstructionDescription]:
        """
        Ожидаем от LLM формат:
        ["описание 1", "описание 2", ...]
        Возвращаем List[InstructionDescription] с приоритетами по порядку.
        """
        raw = raw.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)
            raw = raw.strip()

        strings: List[str] = []
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                strings = [str(d) for d in data if d]
            elif isinstance(data, dict):
                for v in data.values():
                    if isinstance(v, list):
                        strings = [str(d) for d in v if d]
                        break
        except json.JSONDecodeError:
            match = re.search(r"\[.*?\]", raw, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(0))
                    strings = [str(d) for d in data if d]
                except json.JSONDecodeError:
                    pass

        if not strings and raw:
            strings = [raw]

        return [
            InstructionDescription(description=s, priority=i + 1)
            for i, s in enumerate(strings)
        ]

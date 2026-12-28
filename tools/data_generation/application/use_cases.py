# tools/data_generation/application/use_cases.py
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict
from framework_domain.entity_types import DataRecord, GenerationRequirements, Entity
from tools.data_generation.application.interfaces import (
    ILLMClient,
    IPromptBuilder,
    IDatasetRepository,
    ISynonymsRepository,
    IBioTagger,
    ICrossEncoderDatasetRepository,
)


class GenerateTicketsUseCase:
    """
    Генерирует обучающие тикеты через LLM.
    Вход:  GenerationRequirements (объектная модель требований)
    Выход: List[DataRecord] сохранённых в IDatasetRepository.

    BioTagger получает entity_index чтобы формировать составные метки
    вида B-DOCUMENT_SF, B-DOCUMENT_NAKL и т.д. по EntityValue.code.
    """

    def __init__(
        self,
        llm: ILLMClient,
        prompt_builder: IPromptBuilder,
        repository: IDatasetRepository,
        tagger: IBioTagger,
        entity_index: dict = None,
    ):
        self.llm            = llm
        self.prompt_builder = prompt_builder
        self.repository     = repository
        # Передаём entity_index в tagger если он поддерживает
        if entity_index and hasattr(tagger, 'entity_index'):
            tagger.entity_index = entity_index
        self.tagger         = tagger

    def execute(
        self,
        requirements: GenerationRequirements,
        total: int,
        per_value: int = 20,
    ) -> List[DataRecord]:
        """
        Генерирует тикеты по каждому EntityValue отдельно.

        Для каждой Entity с values → для каждого EntityValue →
        генерирует per_value тикетов где это значение (или его синонимы)
        встречается в тексте в разных словоформах и контекстах.

        Это даёт равномерное покрытие всех значений и их словоформ,
        что необходимо для обучения BERT-per-entity модели.

        per_value: количество тикетов на каждое значение Entity
        total: используется только если у Entity нет values (свободный текст)
        """
        new_records: List[DataRecord] = []

        # Определяем задачи генерации: (entity, entity_value) или просто общий режим
        tasks = []
        for entity in requirements.slots:
            if entity.values:
                for ev in entity.values:
                    tasks.append((entity, ev))

        if tasks:
            print(f"Генерация по значениям Entity: {len(tasks)} задач, {per_value} тикетов на каждую")
            lock = threading.Lock()
            workers = min(5, len(tasks))

            def generate_task(args):
                entity, ev = args
                local_records = []
                collected = 0
                while collected < per_value:
                    remaining = per_value - collected
                    batch_size = min(requirements.tickets_per_batch, remaining)
                    try:
                        user_prompt = self.prompt_builder.build_value_tickets_prompt(
                            batch_size, requirements, entity, ev
                        )
                        raw_text = self.llm.complete(
                            system_prompt=requirements.system_prompt,
                            user_prompt=user_prompt,
                            temperature=requirements.temperature,
                        )
                        items = self._parse(raw_text)
                    except Exception as e:
                        raw_dbg = raw_text if "raw_text" in locals() else "<нет ответа>"
                        print(f"  [{entity.name}] {ev.value!r} Ошибка: {e}. Повтор")
                        print(f"  Сырой ответ: {raw_dbg[:200]!r}")
                        continue

                    for item in items:
                        if not self._validate(item, requirements.classes):
                            continue
                        bio = self.tagger.tag(item["text"], item.get("slots", {}))
                        local_records.append(DataRecord(
                            text=item["text"],
                            class_name=item["class"],
                            annotation=bio,
                        ))
                        collected += 1

                print(f"  [{entity.name}] {ev.value!r} — собрано {collected}/{per_value}")
                return local_records

            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {executor.submit(generate_task, task): task for task in tasks}
                done = 0
                for future in as_completed(futures):
                    done += 1
                    try:
                        records = future.result()
                        with lock:
                            new_records.extend(records)
                    except Exception as e:
                        entity, ev = futures[future]
                        print(f"  [{entity.name}] {ev.value!r} — задача упала: {e}")
                    print(f"  Прогресс: {done}/{len(tasks)} задач завершено")
        else:
            # Сущности без values — старый режим по классам
            print(f"Генерация по классам. Цель: {total} шт.")
            while len(new_records) < total:
                remaining = total - len(new_records)
                batch_size = min(requirements.tickets_per_batch, remaining)
                try:
                    user_prompt = self.prompt_builder.build_tickets_prompt(
                        batch_size, requirements
                    )
                    raw_text = self.llm.complete(
                        system_prompt=requirements.system_prompt,
                        user_prompt=user_prompt,
                        temperature=requirements.temperature,
                    )
                    items = self._parse(raw_text)
                except Exception as e:
                    raw_dbg = raw_text if "raw_text" in locals() else "<нет ответа>"
                    print(f"Ошибка LLM: {e}. Повтор")
                    print(f"Сырой ответ: {raw_dbg[:300]!r}")
                    continue

                for item in items:
                    if not self._validate(item, requirements.classes):
                        continue
                    bio = self.tagger.tag(item["text"], item.get("slots", {}))
                    new_records.append(DataRecord(
                        text=item["text"],
                        class_name=item["class"],
                        annotation=bio,
                    ))

        existing = self.repository.load()
        self.repository.save(existing + new_records)
        print(f"Добавлено {len(new_records)}. Всего: {len(existing) + len(new_records)}")
        return new_records

    def _parse(self, raw: str) -> list:
        raw = raw.strip()
        if not raw:
            raise ValueError("Пустой ответ от LLM")
        # Снимаем markdown-обёртку ```json ... ```
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)
            raw = raw.strip()
        # Ищем JSON-массив или объект в тексте если ответ не чистый JSON
        if not (raw.startswith("[") or raw.startswith("{")):
            match = re.search(r"[\[{].*[\]}]", raw, re.DOTALL)
            if match:
                raw = match.group(0)
            else:
                raise ValueError(f"JSON не найден в ответе: {raw[:200]!r}")
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return next(iter(data.values())) if data else []
        return []

    def _validate(self, item: dict, classes: List[str]) -> bool:
        """
        Проверяет что тикет содержит корректные данные:
        - есть text и class
        - class из допустимого списка
        - значения слотов соответствуют EntityValue (если entity_index задан)
        """
        if "text" not in item or "class" not in item:
            return False
        if item["class"] not in classes:
            return False

        # Проверяем значения слотов если есть entity_index
        slots = item.get("slots", {})
        for slot_name, slot_value in slots.items():
            if not slot_value:
                return False
            entity = self.tagger.entity_index.get(slot_name) if hasattr(self.tagger, 'entity_index') else None
            if entity and entity.values:
                # Значение должно совпадать с ev.value или ev.synonyms
                all_variants = set()
                for ev in entity.values:
                    all_variants.add(ev.value.lower())
                    all_variants.update(s.lower() for s in ev.synonyms)
                if str(slot_value).lower() not in all_variants:
                    return False  # LLM придумал значение не из справочника

        return True


class GenerateCrossEncoderDataUseCase:
    """
    Генерирует обучающие пары для CrossEncoder через LLM.

    Для каждой сущности и каждого её EntityValue просит LLM сгенерировать:
      - позитивные примеры (label=1): тексты тикетов где это значение встречается
      - негативные примеры (label=0): тексты тикетов где встречается другое значение

    Формат каждой записи:
      {"query": str, "candidate": str, "entity_name": str, "label": int}

    query     — текст тикета
    candidate — display_text кандидата (value + synonyms через пробел)
    label     — 1 если кандидат подходит, 0 если нет
    """

    def __init__(
        self,
        llm:        ILLMClient,
        prompt_builder: IPromptBuilder,
        repository: "ICrossEncoderDatasetRepository",
    ):
        self.llm            = llm
        self.prompt_builder = prompt_builder
        self.repository     = repository

    def execute(
        self,
        requirements: GenerationRequirements,
        n_per_value:  int = 10,
    ) -> List[Dict]:
        """
        n_per_value — количество позитивных примеров на каждое EntityValue.
        Негативных примеров генерируется столько же — по одному от каждого
        другого значения той же сущности.
        """
        import json, re

        existing = self.repository.load()
        new_records: List[Dict] = []

        for entity in requirements.slots:
            if not entity.values:
                continue

            print(f"[CrossEncoder] Сущность: {entity.name} ({len(entity.values)} значений)")

            user_prompt = self.prompt_builder.build_cross_encoder_prompt(
                entity, n_per_value
            )
            try:
                raw = self.llm.complete(
                    system_prompt=requirements.system_prompt,
                    user_prompt=user_prompt,
                    temperature=requirements.temperature,
                )
                records = self._parse(raw, entity.name)
                new_records.extend(records)
                print(f"  Получено {len(records)} пар")
            except Exception as e:
                print(f"  Ошибка для {entity.name}: {e}. Пропуск.")

        self.repository.save(existing + new_records)
        print(f"CrossEncoder датасет: добавлено {len(new_records)}, "
              f"всего {len(existing) + len(new_records)}")
        return new_records

    def _parse(self, raw: str, entity_name: str) -> List[Dict]:
        raw = raw.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)
            raw = raw.strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            data = json.loads(match.group(0)) if match else []

        result = []
        for item in data:
            if not all(k in item for k in ("query", "candidate", "label")):
                continue
            result.append({
                "query":       item["query"],
                "candidate":   item["candidate"],
                "entity_name": entity_name,
                "label":       int(item["label"]),
            })
        return result


class GenerateSynonymsUseCase:
    """
    Генерирует синонимы для значений слотов через LLM.
    Вход:  GenerationRequirements (берём слоты — List[Entity])
    Выход: List[Entity] с уже применёнными синонимами в EntityValue.synonyms
    Формат хранения: {slot_name: {base_value: [synonyms]}}
    """

    def __init__(
        self,
        llm: ILLMClient,
        prompt_builder: IPromptBuilder,
        repository: ISynonymsRepository,
    ):
        self.llm            = llm
        self.prompt_builder = prompt_builder
        self.repository     = repository

    def execute(self, requirements: GenerationRequirements) -> List[Entity]:
        print(f"Генерация синонимов для {len(requirements.slots)} слотов.")

        # Загружаем существующие синонимы
        existing = self.repository.load()

        updated_entities: List[Entity] = []

        for entity in requirements.slots:
            if not entity.values:
                continue

            print(f"Слот: {entity.name} ({len(entity.values)} значений)")
            try:
                user_prompt = self.prompt_builder.build_synonyms_prompt(entity)
                raw_text = self.llm.complete(
                    system_prompt=requirements.system_prompt,
                    user_prompt=user_prompt,
                    temperature=requirements.temperature,
                )
                new_synonyms = self._parse(raw_text)
            except Exception as e:
                print(f"Ошибка LLM для {entity.name}: {e}. Пропуск")
                continue

            # Применяем синонимы напрямую к EntityValue
            slot_existing = existing.get(entity.name, {})
            for ev in entity.values:
                all_synonyms = list(slot_existing.get(ev.value, []))
                new = new_synonyms.get(ev.value, [])
                existing_set = set(s.lower() for s in ev.synonyms + all_synonyms)
                for s in new:
                    if s.lower() not in existing_set:
                        all_synonyms.append(s)
                        existing_set.add(s.lower())
                ev.synonyms = list(dict.fromkeys(ev.synonyms + all_synonyms))

            # Обновляем индекс для сохранения
            existing[entity.name] = {
                ev.value: [s for s in ev.synonyms]
                for ev in entity.values
            }
            updated_entities.append(entity)
            print(f"{entity.name}: обновлено {len(entity.values)} значений")

        self.repository.save(existing)
        print(f"Синонимы сохранены для {len(updated_entities)} слотов.")
        return updated_entities

    def _parse(self, raw: str) -> dict:
        raw = raw.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```[a-z]*\n?", "", raw)
            raw = re.sub(r"\n?```$", "", raw)
            raw = raw.strip()

        if raw.endswith("]") and not raw.endswith("]}"):
            raw = raw[:-1] + "}"

        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group(0))
                    return data if isinstance(data, dict) else {}
                except json.JSONDecodeError:
                    pass
            print("Ошибка парсинга синонимов:", raw[:200])
            return {}
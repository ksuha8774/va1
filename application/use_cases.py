# application/use_cases.py
from typing import List
from framework_domain.entity_types import ProcessedTicket, Frame, SlotValue, SlotDescription, Category
from application.interfaces import (
    ITicketClassifier, ProcessTextFromEntity, INerUniversalExtractor,
    ISchemaRepository, IVectorRepository, ICrossEncoderRanker, ISlotPostprocessor,
)
from application.slot_rules import FrameSlotPostprocessor


class AnalyzeTicketUniversalUseCase:
    """
    Ветка 1: Классификация + Универсальные слоты (BERT NER без схемы).
    """

    def __init__(self, classifier: ITicketClassifier, universal_extractor: INerUniversalExtractor,
                 schema: ISchemaRepository = None):
        self.classifier = classifier
        self.universal_extractor = universal_extractor
        self.schema = schema

    def execute(self, ticket_text: str) -> ProcessedTicket:
        clean_text = ticket_text.strip()
        class_name, confidence = self.classifier.classify(clean_text)
        universal_slots = self.universal_extractor.extract_universal(clean_text)

        category = None
        if self.schema:
            frame = self.schema.get_frame(class_name)
            category = frame.category if frame else None

        return ProcessedTicket(
            ticket_text=clean_text,
            class_confidence=confidence,
            universal_slots=universal_slots,
            specific_slots=[],
            category=category,
        )


class AnalyzeTicketSpecificSimpleUseCase:
    """
    Ветка 2: Классификация + извлечение всех известных слотов без схемы.
    Использует тот же SmartEntityExtractor что и режим 3, но перебирает
    все слоты домена, а не только те, что заданы во фрейме класса.
    """

    def __init__(
        self,
        classifier: ITicketClassifier,
        extractor: ProcessTextFromEntity,
        all_slots: List[SlotDescription],
        schema: ISchemaRepository = None,
    ):
        self.classifier = classifier
        self.extractor = extractor
        self.all_slots = all_slots
        self.schema = schema

    def execute(self, ticket_text: str) -> ProcessedTicket:
        clean_text = ticket_text.strip()
        class_name, confidence = self.classifier.classify(clean_text)

        specific_slots: List[SlotValue] = []
        for slot_desc in self.all_slots:
            extracted = self.extractor(text=clean_text, frame=slot_desc)
            if extracted:
                specific_slots.extend(extracted)

        category = None
        if self.schema:
            frame = self.schema.get_frame(class_name)
            category = frame.category if frame else None

        return ProcessedTicket(
            ticket_text=clean_text,
            class_confidence=confidence,
            universal_slots=[],
            specific_slots=specific_slots,
            category=category,
        )


class AnalyzeTicketSchemaDrivenUseCase:
    """
    Ветка 3: Классификация → поиск фрейма в CLASS_SCHEMA → извлечение слотов по схеме
    """

    def __init__(
        self,
        classifier: ITicketClassifier,
        extractor: ProcessTextFromEntity,  # SmartEntityExtractor или GliNerProcessFromEntity
        schema: ISchemaRepository,
        postprocessor: ISlotPostprocessor = None,
        *, apply_slot_rules: bool = True,
    ):
        self.classifier = classifier
        self.extractor = extractor
        domain_processor = postprocessor if postprocessor is not None else getattr(schema, "postprocessor", None)
        self.postprocessor = FrameSlotPostprocessor(domain_processor)
        self.apply_slot_rules = apply_slot_rules
        self.schema = schema 
        

    def execute(self, ticket_text: str, *, classify=None) -> ProcessedTicket:
        clean_text = ticket_text.strip()

        # 1. Классификация
        class_name, confidence = (classify or self.classifier.classify)(clean_text)

        # 2. Получаем фрейм для класса
        frame = self.schema.get_frame(class_name)
        if not frame:
            frame = Frame(slots=[])

        # 3. Обходим слоты фрейма и извлекаем значения
        specific_slots: List[SlotValue] = []
        for slot_desc in frame.slots:
            extracted = self.extractor(text=clean_text, frame=slot_desc)
            if extracted:
                specific_slots.extend(extracted)

        if self.apply_slot_rules and frame.category is not None:
            specific_slots = self.postprocessor.process(clean_text, frame, specific_slots)

        category = frame.category if frame else None
        return ProcessedTicket(
            ticket_text=clean_text,
                        class_confidence=confidence,
            universal_slots=[],
            specific_slots=specific_slots,
            category=category,
        )


class AnalyzeTicketRagUseCase:
    """
    Режим 4: Полная классификация на эмбеддингах.

    Классификация категории — kNN по Chroma:
        текст → bge-m3 → top-K тикетов → голосование → category_name

    Извлечение слотов — двухэтапный retrieval + ranking по всем сущностям:
        Stage 1: текст → bge-m3 → Chroma[entities] → top-K кандидатов EntityValue
        Stage 2: CrossEncoder(текст, кандидат) → rank_score → лучший EntityValue

    В отличие от режимов 1-3 не использует BERT-классификатор и NER —
    вся обработка идёт через векторные представления.
    """

    def __init__(
        self,
        vector_repo: IVectorRepository,
        ranker:      ICrossEncoderRanker,
        schema:      ISchemaRepository,
        all_slots: List[SlotDescription] = None,
    ):
        self.vector_repo = vector_repo
        self.ranker      = ranker
        self.schema      = schema
        self.all_slots = (all_slots if all_slots is not None else
                          list({slot.entity.name: slot for frame in schema.get_schema().values()
                                for slot in frame.slots}.values()))

    def execute(self, ticket_text: str) -> ProcessedTicket:
        clean_text = ticket_text.strip()

        # ── Шаг 1: kNN классификация ─────────────────────────────────────────
        result = self.vector_repo.classify(clean_text)
        if result is None:
            # База пустая — возвращаем тикет без класса и слотов
            raise RuntimeError(
                "Векторная база тикетов пустая. "
                "Выполните 'chroma import' для синхронизации из ES."
            )
        class_name, confidence = result

        # Получаем объект Category из схемы
        frame    = self.schema.get_frame(class_name)
        category = frame.category if frame else Category(name=class_name)

        # ── Шаг 2: извлечение слотов по всем сущностям ───────────────────────
        specific_slots: List[SlotValue] = []

        for slot_desc in self.all_slots:
            entity = slot_desc.entity

            # Stage 1: семантический поиск кандидатов по коллекции сущностей
            candidates = self.vector_repo.search_entities(
                text=clean_text,
                entity_name=entity.name,
            )
            if not candidates:
                continue

            # Stage 2: CrossEncoder ранжирует кандидатов относительно текста
            ranked = self.ranker.rank(text=clean_text, candidates=candidates)
            if not ranked:
                continue

            # Берём лучшего кандидата — у него наибольший rank_score
            best = ranked[0]
            specific_slots.append(SlotValue(
                text_value  = best["value"],
                raw_text    = best["display_text"],
                description = slot_desc,
                score       = best["rank_score"],
            ))

        return ProcessedTicket(
            ticket_text      = clean_text,
            class_confidence = confidence,
            universal_slots  = [],
            specific_slots   = specific_slots,
            category         = category,
        )

class AnalyzeTicketLLMUseCase:
    """
    Режим 4: Полный анализ тикета через LLM.

    LLM получает текст тикета, список классов и список сущностей —
    и за один запрос возвращает класс и слоты.
    Не использует BERT, CrossEncoder или Chroma.

    Замена провайдера LLM = одна строка в .env:
        LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
    """

    def __init__(self, analyzer, schema: ISchemaRepository):
        """
        analyzer — экземпляр LLMAnalyzer
        schema   — репозиторий схемы для получения фрейма класса
        """
        self.analyzer = analyzer
        self.schema   = schema

        # Список классов и слотов — строится один раз при инициализации
        frames = list(schema.get_schema().values())
        self.class_names = [f.category.name for f in frames if f.category]
        self.all_slots = list({sd.entity.name: sd for f in frames for sd in f.slots}.values())

    def execute(self, ticket_text: str) -> ProcessedTicket:
        clean_text = ticket_text.strip()

        # Получаем слоты фрейма если класс известен заранее — иначе все
        result = self.analyzer.analyze(
            text=clean_text,
            class_names=self.class_names,
            slot_descriptions=self.all_slots,
        )

        class_name = result["class"]
        confidence = result["confidence"]

        # Получаем объект Category из схемы
        frame    = self.schema.get_frame(class_name)
        category = frame.category if frame else Category(name=class_name)

        # Строим SlotValue из ответа LLM
        specific_slots: List[SlotValue] = []
        for slot_data in result["slots"]:
            entity_name = slot_data["entity"]
            value       = slot_data["value"]
            score       = slot_data["score"]

            # Ищем SlotDescription для данной сущности
            slot_desc = next(
                (sd for sd in self.all_slots if sd.entity.name == entity_name),
                None
            )
            if slot_desc is None:
                continue

            sv = SlotValue(
                text_value  = value,
                raw_text    = value,
                description = slot_desc,
                score       = score,
            )
            specific_slots.append(sv)

        return ProcessedTicket(
            ticket_text      = clean_text,
            category         = category,
            class_confidence = confidence,
            universal_slots  = [],
            specific_slots   = specific_slots,
        )


class AnnotateTicketsUseCase:
    """
    Разметка тикетов для обучающей выборки.

    Шаг 1 — Классификация через LLM
    Шаг 2 — BIO-разметка слотов через словарь EntityValue
    Шаг 3 — Формирование записей в формате ner_specific_tickets.json

    Результат сохраняется в:
      - tikety_train.json    (для классификатора)
      - ner_specific_tickets.json (для NER)
    """

    REVIEW_THRESHOLD = 0.7   # уверенность ниже порога → needs_review=True

    def __init__(
        self,
        llm_analyzer,
        schema:    ISchemaRepository,
        all_slots: List[SlotDescription],
    ):
        self.llm      = llm_analyzer
        self.schema   = schema
        self.all_slots = all_slots
        # Список классов для LLM
        self._class_names = [
            f.category.name
            for f in schema.get_schema().values()
        ]

    def annotate(self, texts: List[str], start_id: int = 1):
        """
        Размечает список текстов тикетов.

        Возвращает генератор событий прогресса и финальный результат:
        {
            "clf_records":  [...],   # для tikety_train.json
            "ner_records":  [...],   # для ner_specific_tickets.json
            "stats": {
                "total":        N,
                "auto":         N,   # уверенность >= порога
                "needs_review": N,   # уверенность < порога
                "errors":       N,
            }
        }
        """
        from infrastructure.bio_tagger import simple_tokenize, bio_tag

        clf_records  = []
        ner_records  = []
        auto         = 0
        needs_review = 0
        errors       = 0

        for i, text in enumerate(texts, 1):
            text = text.strip()
            if not text:
                continue

            try:
                # Шаг 1 — LLM классификация
                result     = self.llm.analyze(
                    text              = text,
                    class_names       = self._class_names,
                    slot_descriptions = [],
                )
                class_name = result["class"]
                confidence = float(result["confidence"])
                is_review  = confidence < self.REVIEW_THRESHOLD

                # Шаг 2 — BIO-разметка
                frame         = self.schema.get_frame(class_name)
                active_slots  = (
                    [s.entity.name for s in frame.slots]
                    if frame else ["ACTION", "DOCUMENT", "ERROR_MSG"]
                )
                tokens = simple_tokenize(text)
                labels = bio_tag(tokens, self.all_slots, active_slots)

                # Шаг 3 — формируем записи
                clf_records.append({
                    "Текстовое описание проблемы": text,
                    "Класс": class_name,
                })

                ner_records.append({
                    "id":           f"A{start_id + i:04d}",
                    "class":        class_name,
                    "confidence":   round(confidence, 4),
                    "needs_review": is_review,
                    "active_slots": active_slots,
                    "text":         text,
                    "tokens":       tokens,
                    "labels":       labels,
                    "ner_tags":     [[t, l] for t, l in zip(tokens, labels)],
                })

                if is_review:
                    needs_review += 1
                else:
                    auto += 1

                yield {
                    "type":       "progress",
                    "index":      i,
                    "total":      len(texts),
                    "text":       text[:60],
                    "class":      class_name,
                    "confidence": round(confidence, 4),
                    "review":     is_review,
                }

            except Exception as e:
                errors += 1
                yield {
                    "type":  "error",
                    "index": i,
                    "text":  text[:60],
                    "error": str(e),
                }

        yield {
            "type":    "done",
            "result":  {
                "clf_records":  clf_records,
                "ner_records":  ner_records,
                "stats": {
                    "total":        len(clf_records),
                    "auto":         auto,
                    "needs_review": needs_review,
                    "errors":       errors,
                },
            }
        }

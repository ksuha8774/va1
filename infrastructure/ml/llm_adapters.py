# infrastructure/ml/llm_adapters.py
"""
LLM-адаптер для анализа тикетов.
Используется в AnalyzeTicketLLMUseCase (режим 3).

LLM получает текст тикета, список классов и список сущностей
и за один запрос возвращает класс и слоты.
Не зависит от BERT, CrossEncoder или Chroma.
"""
import json
import re
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


class LLMAnalyzer:
    """
    Полный анализ тикета через LLM за один запрос.
    Определяет класс и извлекает слоты.
    """

    def __init__(self, client):
        self.client = client

    @classmethod
    def from_config(cls) -> "LLMAnalyzer":
        """Создаёт анализатор из конфигурации .env."""
        from tools.data_generation.infrastructure.llm_client import UniversalLLMClient
        client = UniversalLLMClient.from_config()
        return cls(client=client)

    def analyze(
        self,
        text: str,
        class_names: List[str],
        slot_descriptions: list,
    ) -> Dict[str, Any]:
        """
        Анализирует тикет — класс и слоты за один запрос к LLM.

        Возвращает:
        {
            "class":      "название класса",
            "confidence": 0.95,
            "slots": [
                {"entity": "DOCUMENT", "value": "реализация", "score": 0.9}
            ]
        }
        """
        classes_text = "\n".join(
            f"  {i+1}. {c}" for i, c in enumerate(class_names)
        )

        entities_text = ""
        for sd in slot_descriptions:
            entity = sd.entity
            values = [ev.value for ev in entity.values[:8]]
            values_str = ", ".join(values) if values else "любое"
            entities_text += f"  - {entity.name} (примеры: {values_str})\n"

        system_prompt = (
            "Ты система анализа обращений в техподдержку 1С/WMS. "
            "Определи класс обращения и извлеки именованные сущности. "
            "Отвечай ТОЛЬКО JSON без пояснений и markdown:\n"
            "{\n"
            '  "class": "название класса точно как в списке",\n'
            '  "confidence": 0.95,\n'
            '  "slots": [\n'
            '    {"entity": "ИМЯ_СУЩНОСТИ", "value": "найденное значение", "score": 0.9}\n'
            "  ]\n"
            "}\n\n"
            "Правила:\n"
            "- class — точное название из списка\n"
            "- confidence — уверенность 0.0-1.0\n"
            "- slots — только явно упомянутые в тексте сущности\n"
            "- value — нормализованное значение\n"
            "- Если слотов нет — slots: []"
        )

        user_prompt = (
            f"Текст обращения:\n{text}\n\n"
            f"Допустимые классы:\n{classes_text}\n\n"
            f"Сущности для извлечения:\n{entities_text}\n"
            f"Верни JSON."
        )

        try:
            response = self.client.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.1,
            )
            return self._parse_response(response, class_names)

        except Exception as e:
            logger.warning(f"LLMAnalyzer ошибка: {e}")
            return {
                "class":      class_names[0] if class_names else "Неизвестно",
                "confidence": 0.0,
                "slots":      [],
            }

    def _parse_response(self, text: str, class_names: List[str]) -> Dict[str, Any]:
        text = re.sub(r"```json|```", "", text).strip()
        m = re.search(r"\{.*\}", text, re.DOTALL)
        data = json.loads(m.group(0) if m else text)

        class_name = data.get("class", "").strip()
        if class_name not in class_names:
            class_name = self._find_closest(class_name, class_names)

        confidence = float(data.get("confidence", 0.5))
        confidence = round(min(max(confidence, 0.0), 1.0), 4)

        slots = []
        for s in data.get("slots", []):
            entity = s.get("entity", "").strip()
            value  = s.get("value",  "").strip()
            score  = float(s.get("score", 0.8))
            if entity and value:
                slots.append({
                    "entity": entity,
                    "value":  value,
                    "score":  round(min(max(score, 0.0), 1.0), 3),
                })

        return {"class": class_name, "confidence": confidence, "slots": slots}

    def _find_closest(self, name: str, class_names: List[str]) -> str:
        name_lower = name.lower()
        for cls in class_names:
            if name_lower in cls.lower() or cls.lower() in name_lower:
                return cls
        return class_names[0] if class_names else name

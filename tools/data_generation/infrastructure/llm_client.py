# tools/data_generation/infrastructure/llm_client.py
"""
Универсальный LLM-клиент на основе OpenAI-совместимого API.

Работает с любым провайдером который поддерживает OpenAI Chat Completions:
  - Groq:    base_url=https://api.groq.com/openai/v1
  - Gemini:  base_url=https://generativelanguage.googleapis.com/v1beta/openai
  - Ollama:  base_url=http://localhost:11434/v1   api_key=ollama
  - OpenAI:  base_url=https://api.openai.com/v1
  - Любой OpenAI-совместимый эндпоинт

Конфигурация через .env:
  LLM_BASE_URL=http://localhost:11434/v1
  LLM_API_KEY=ollama
  LLM_MODEL=llama3.2
"""
import time
from openai import OpenAI
from tools.data_generation.application.interfaces import ILLMClient


class UniversalLLMClient(ILLMClient):
    """
    Единственная реализация ILLMClient.
    Смена провайдера = смена base_url и api_key в .env.
    """

    def __init__(
        self,
        api_key:     str,
        base_url:    str,
        model:       str,
        max_tokens:  int   = 4096,
        timeout:     float = 120.0,
        retry_delay: float = 5.0,
        stream:      bool  = True,
    ):
        """
        api_key     — ключ провайдера (для Ollama можно передать любую строку)
        base_url    — эндпоинт провайдера
        model       — название модели у провайдера
        max_tokens  — максимум токенов в ответе
        timeout     — таймаут запроса в секундах
        retry_delay — пауза перед повтором при пустом ответе
        stream      — использовать streaming (рекомендуется для длинных ответов)
        """
        self.model       = model
        self.max_tokens  = max_tokens
        self.retry_delay = retry_delay
        self.stream      = stream
        self.client      = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )

    def complete(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ]

        if self.stream:
            return self._complete_stream(messages, temperature)
        else:
            return self._complete_sync(messages, temperature)

    def _complete_sync(self, messages: list, temperature: float) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_tokens,
        )
        content = resp.choices[0].message.content or ""
        if not content.strip():
            time.sleep(self.retry_delay)
            raise ValueError("Пустой ответ от API.")
        return content.strip()

    def _complete_stream(self, messages: list, temperature: float) -> str:
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        chunks        = []
        finish_reason = None

        for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.delta and choice.delta.content:
                chunks.append(choice.delta.content)
            if choice.finish_reason:
                finish_reason = choice.finish_reason

        content = "".join(chunks)

        if finish_reason == "length":
            raise ValueError(
                f"Ответ обрезан (finish_reason=length). "
                f"Увеличь max_tokens (сейчас {self.max_tokens}) "
                f"или уменьши tickets_per_batch."
            )
        if not content.strip():
            time.sleep(self.retry_delay)
            raise ValueError("Пустой ответ от API. Повторяю после паузы.")

        return content.strip()

    @classmethod
    def from_config(cls) -> "UniversalLLMClient":
        """
        Создаёт клиент из конфигурации (config.py / .env).
        Это рекомендуемый способ создания в продакшн-коде.
        """
        from config import cfg
        return cls(
            api_key=cfg.LLM_API_KEY,
            base_url=cfg.LLM_BASE_URL,
            model=cfg.LLM_MODEL,
            max_tokens=cfg.LLM_MAX_TOKENS,
            timeout=cfg.LLM_TIMEOUT,
            stream=cfg.LLM_STREAM,
        )

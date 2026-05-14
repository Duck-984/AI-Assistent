"""
LLM Abstraction Layer для FRIDAY.
Pluggable backend: OpenAI, Anthropic, OpenRouter, или rule-based fallback.

Когда API-ключ недоступен — все агенты работают в rule-based режиме.
Ключ появился → переключаемся на LLM мгновенно.
"""

import os
from typing import Optional


class LLMClient:
    """Обёртка над LLM-провайдерами"""

    def __init__(self):
        self.provider = None
        self.client = None
        self._init_client()

    def _init_client(self):
        """Автоопределение доступного провайдера"""
        # Приоритет: OpenAI > Anthropic > OpenRouter
        if os.environ.get("OPENAI_API_KEY"):
            try:
                import openai
                self.client = openai.OpenAI()
                self.provider = "openai"
                return
            except Exception:
                pass

        if os.environ.get("ANTHROPIC_API_KEY"):
            try:
                import anthropic
                self.client = anthropic.Anthropic()
                self.provider = "anthropic"
                return
            except Exception:
                pass

        if os.environ.get("OPENROUTER_API_KEY"):
            try:
                import openai
                self.client = openai.OpenAI(
                    base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
                    api_key=os.environ["OPENROUTER_API_KEY"]
                )
                self.provider = "openrouter"
                return
            except Exception:
                pass

        self.provider = None
        self.client = None

    @property
    def available(self) -> bool:
        return self.client is not None

    def chat(self, messages: list, model: str = None, **kwargs):
        """Единый интерфейс чата"""
        if not self.client:
            raise RuntimeError("No LLM provider available")

        if self.provider in ("openai", "openrouter"):
            return self.client.chat.completions.create(
                model=model or "gpt-4o-mini",
                messages=messages,
                **kwargs
            )
        elif self.provider == "anthropic":
            # Anthropic API
            system_msg = None
            user_msgs = []
            for m in messages:
                if m["role"] == "system":
                    system_msg = m["content"]
                else:
                    user_msgs.append(m)

            return self.client.messages.create(
                model=model or "claude-3-haiku-20240307",
                system=system_msg,
                messages=user_msgs,
                **{k: v for k, v in kwargs.items() if k != "temperature"},
            )

        raise RuntimeError(f"Unknown provider: {self.provider}")


_llm_instance: Optional[LLMClient] = None


def get_llm() -> Optional[LLMClient]:
    """Получить (лениво) экземпляр LLM-клиента"""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = LLMClient()
    return _llm_instance if _llm_instance.available else None


def is_llm_available() -> bool:
    """Проверить доступность LLM"""
    return get_llm() is not None
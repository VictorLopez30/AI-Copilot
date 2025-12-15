from __future__ import annotations

import os
from typing import Dict, List, Optional

try:
    from groq import Groq
except ImportError:  
    Groq = None


class GroqProvider:
    def __init__(self, api_key: Optional[str], timeout: float):
        if not Groq:
            raise RuntimeError("Groq package not available")
        self.client = Groq(api_key=api_key, timeout=timeout)

    def generate(self, messages: List[Dict[str, str]], **kwargs):
        return self.client.chat.completions.create(**kwargs, messages=messages)


def build_provider(timeout: float):
    api_key = os.getenv("GROQ_API_KEY")
    return GroqProvider(api_key=api_key, timeout=timeout)

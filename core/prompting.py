from __future__ import annotations

from typing import List, Dict

SYSTEM_PROMPT = ("Eres AI Copilot, un asistente conciso y útil. Responde en español,con tono breve y concreto. Usa listas cortas cuando aplique. Rechaza solicitudes inseguras o ilegales de forma educada. Mantén respuestas <= 120 palabras. Si no tienes contexto, dilo.")


def sanitize_text(text: str) -> str:
    cleaned = "".join(ch for ch in text or "" if ch.isprintable())
    return cleaned.strip()


def truncate_history(history: List[Dict[str, str]], max_turns: int = 4) -> List[Dict[str, str]]:
    if max_turns < 1:
        return []
    max_messages = max_turns * 2
    return history[-max_messages:]


def build_messages(history: List[Dict[str, str]], user_input: str, max_turns: int = 4) -> List[Dict[str, str]]:

    safe_input = sanitize_text(user_input)
    trimmed_history = truncate_history(history, max_turns=max_turns)
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(trimmed_history)
    messages.append({"role": "user", "content": safe_input})
    return messages

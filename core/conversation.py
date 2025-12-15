from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from core.prompting import build_messages, sanitize_text, truncate_history


def detect_intent(text: str) -> Tuple[str, str]:
    if not text:
        return "none", ""
    lowered = text.lower().strip()
    for prefix, intent in [
        ("/nota", "note"),
        ("/recordatorio", "reminder"),
        ("/recordatorio ", "reminder"),
        ("/agenda", "agenda"),
        ("/busqueda", "search"),
    ]:
        if lowered.startswith(prefix):
            payload = text[len(prefix) :].strip()
            return intent, payload
    return "none", text


def _parse_agenda_payload(payload: str) -> Optional[str]:
    if not payload:
        return None
    parts = payload.split()
    if len(parts) < 2:
        return None  
    
    date_str = parts[0]
    parsed_time = None
    title_start_idx = 1
    if len(parts) >= 2:
        candidate_time = parts[1]
        for tfmt in ("%H:%M", "%H:%M:%S"):
            try:
                parsed_time = datetime.strptime(candidate_time, tfmt).time()
                title_start_idx = 2
                break
            except ValueError:
                parsed_time = None
                title_start_idx = 1
    title = " ".join(parts[title_start_idx:]) if title_start_idx < len(parts) else ""

    date_formats = ["%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"]

    parsed_date = None
    for fmt in date_formats:
        try:
            parsed_date = datetime.strptime(date_str, fmt).date()
            break
        except ValueError:
            continue
    if not parsed_date:
        return None  

    date_part = parsed_date.isoformat()
    if parsed_time:
        time_part = parsed_time.strftime("%H:%M")
        return f"{date_part} {time_part} - {title or '(sin título)'}"
    return f"{date_part} (todo el dia) - {title or '(sin título)'}"


@dataclass
class ConversationState:
    history: List[Dict[str, str]] = field(default_factory=list)  
    notes: List[str] = field(default_factory=list)
    reminders: List[str] = field(default_factory=list)
    agenda: List[str] = field(default_factory=list)
    retries: int = 0
    fallbacks: int = 0
    turns: int = 0  
    max_turns: int = 20
    max_context_turns: int = 4

    def reset_context(self) -> None:
        self.history = []
        self.turns = 0

    def append_user(self, content: str) -> None:
        self.history.append({"role": "user", "content": content})
        self.history = truncate_history(self.history, max_turns=self.max_context_turns)

    def append_assistant(self, content: str) -> None:
        self.history.append({"role": "assistant", "content": content})
        self.history = truncate_history(self.history, max_turns=self.max_context_turns)


def update_state(state: ConversationState, user_input: str) -> Dict[str, Optional[str]]:

    safe_input = sanitize_text(user_input)

    def closing_response():
        state.reset_context()
        closing = "Hemos llegado al límite de turnos (20). Reiniciemos el hilo."
        return {"intent": "limit", "response": closing, "messages": None, "final": True}

    intent, payload = detect_intent(safe_input)

    if intent == "note":
        state.notes.append(payload)
        state.turns += 1
        if state.turns >= state.max_turns:
            return closing_response()
        ack = f"Nota guardada: {payload or 'vacía'}"
        state.append_user(safe_input)
        state.append_assistant(ack)
        return {"intent": intent, "response": ack, "messages": None, "final": False}

    if intent == "reminder":
        state.reminders.append(payload)
        state.turns += 1
        if state.turns >= state.max_turns:
            return closing_response()
        ack = f"Recordatorio guardado: {payload or 'vacío'}"
        state.append_user(safe_input)
        state.append_assistant(ack)
        return {"intent": intent, "response": ack, "messages": None, "final": False}

    if intent == "agenda":
        normalized = _parse_agenda_payload(payload)
        state.turns += 1
        if state.turns >= state.max_turns:
            return closing_response()
        state.append_user(safe_input)
        if normalized is None:
            error_msg = "No pude añadir a la agenda: revisa la fecha (usa YYYY-MM-DD o DD/MM/YYYY) y hora opcional HH:MM."
            state.append_assistant(error_msg)
            return {"intent": intent, "response": error_msg, "messages": None, "final": False}
        state.agenda.append(normalized)
        ack = f"Agenda actualizada: {normalized or 'vacía'}"
        state.append_assistant(ack)
        return {"intent": intent, "response": ack, "messages": None, "final": False}

    if intent == "search":
        state.turns += 1
        if state.turns >= state.max_turns:
            return closing_response()
        query = payload or safe_input
        # Route to LLM with a concise “search-like” instruction.
        search_prompt = (
            f"Actúa como buscador. Pregunta: {query}. "
            "Entrega 3 bullets cortos con datos clave y una frase de advertencia si hay incertidumbre. "
            "Sin relleno ni conclusiones largas."
        )
        messages = build_messages(
            history=state.history,
            user_input=search_prompt,
            max_turns=state.max_context_turns,
        )
        state.append_user(safe_input)
        return {"intent": intent, "response": None, "messages": messages, "final": False}
    
    state.turns += 1
    if state.turns >= state.max_turns:
        return closing_response()
    messages = build_messages(
        history=state.history,
        user_input=safe_input,
        max_turns=state.max_context_turns,
    )
    state.append_user(safe_input)
    return {"intent": "chat", "response": None, "messages": messages, "final": False}

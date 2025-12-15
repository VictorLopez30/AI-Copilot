from core.conversation import ConversationState, update_state


def test_update_state_handles_note():
    state = ConversationState()
    result = update_state(state, "/nota comprar leche")
    assert result["intent"] == "note"
    assert state.notes == ["comprar leche"]
    assert "comprar leche" in result["response"]
    assert len(state.history) == 2


def test_context_truncation_keeps_last_turns():
    state = ConversationState(max_context_turns=1)
    r1 = update_state(state, "hola")
    state.append_assistant("respuesta 1")
    r2 = update_state(state, "otro turno")
    state.append_assistant("respuesta 2")
    assert r1["intent"] == "chat"
    assert r2["intent"] == "chat"
    assert len(state.history) == 2
    assert state.history[-1]["content"] == "respuesta 2"


def test_limit_turns_returns_final():
    state = ConversationState(turns=19)
    result = update_state(state, "hola")
    assert result["final"] is True
    assert "límite" in result["response"].lower()


def test_update_state_handles_agenda():
    state = ConversationState()
    result = update_state(state, "/agenda 2025-12-21 10:00 reunión viernes")
    assert result["intent"] == "agenda"
    assert state.agenda[0].startswith("2025-12-21 10:00")
    assert "Agenda actualizada" in result["response"]


def test_update_state_parses_agenda_date_time():
    state = ConversationState()
    result = update_state(state, "/agenda 21/12/2025 10:00 Reunión de planificación")
    assert result["intent"] == "agenda"
    assert state.agenda[0].startswith("2025-12-21 10:00 - Reunión de planificación")
    assert "Agenda actualizada" in result["response"]


def test_update_state_all_day_without_time():
    state = ConversationState()
    result = update_state(state, "/agenda 2025-12-25 Navidad en familia")
    assert result["intent"] == "agenda"
    assert state.agenda[0].startswith("2025-12-25 (todo el dia)")
    assert "Agenda actualizada" in result["response"]


def test_update_state_rejects_bad_agenda_date():
    state = ConversationState()
    result = update_state(state, "/agenda 32/13/2025 Reu")
    assert result["intent"] == "agenda"
    assert not state.agenda  
    assert "No pude añadir" in result["response"]

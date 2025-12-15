from core import prompting


def test_system_prompt_persisted():
    msgs = prompting.build_messages([], "hola")
    assert msgs[0]["role"] == "system"
    assert prompting.SYSTEM_PROMPT in msgs[0]["content"]


def test_truncate_history_max_turns():
    history = [{"role": "user", "content": f"u{i}"} for i in range(10)]
    trimmed = prompting.truncate_history(history, max_turns=3)
    assert len(trimmed) == 6
    assert trimmed[0]["content"] == "u4"
    assert trimmed[-1]["content"] == "u9"


def test_build_messages_sanitizes_input():
    msgs = prompting.build_messages([], "hola\u0007 mundo")
    assert msgs[-1]["content"] == "hola mundo"

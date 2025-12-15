from types import SimpleNamespace

from services.llm import LLMClient, LLMConfig


class ServerError(Exception):
    def __init__(self, status=500):
        self.status = status
        super().__init__(f"status {status}")


class ClientError(Exception):
    def __init__(self, status_code=401):
        self.status_code = status_code
        super().__init__(f"status {status_code}")


def fake_success_response(content="ok"):
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice], usage={"prompt_tokens": 1}, id="req_test")


def test_retry_then_fallback_on_server_error(monkeypatch):
    attempts = {"n": 0}

    def transport(_messages):
        attempts["n"] += 1
        raise ServerError()

    cfg = LLMConfig(max_retries=1, backoff_base=0)  
    client = LLMClient(config=cfg, transport=transport)
    result = client.generate([{"role": "user", "content": "hola"}])
    assert result.fallback is True
    assert attempts["n"] == 2 
    assert client.retries == 1


def test_no_retry_on_client_error():
    def transport(_messages):
        raise ClientError(status_code=400)

    cfg = LLMConfig(max_retries=2, backoff_base=0)
    client = LLMClient(config=cfg, transport=transport)
    result = client.generate([{"role": "user", "content": "hola"}])
    assert result.fallback is True
    assert client.retries == 0  


def test_success_after_one_retry(monkeypatch):
    attempts = {"n": 0}

    def transport(_messages):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ServerError()
        return fake_success_response("listo")

    cfg = LLMConfig(max_retries=2, backoff_base=0)
    client = LLMClient(config=cfg, transport=transport)
    result = client.generate([{"role": "user", "content": "hola"}])
    assert result.fallback is False
    assert result.content == "listo"
    assert attempts["n"] == 2
    assert client.retries == 1

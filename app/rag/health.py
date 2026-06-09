"""Pre-flight checks for Ollama and Qdrant before indexing or chat."""

import json
import urllib.error
import urllib.request

from app.config import settings


def _fetch_ollama_models() -> list[str] | None:
    """Return installed Ollama model names, or None if Ollama is unreachable."""
    url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            if response.status != 200:
                return None
            data = json.loads(response.read().decode())
            return [m.get("name", "") for m in data.get("models", [])]
    except Exception:
        return None


def _is_model_installed(required: str, installed: list[str]) -> bool:
    """
    Check whether a required model is available in Ollama.

    Handles names like 'llama3.2:3b' (colon is part of model name)
    and 'nomic-embed-text' matching 'nomic-embed-text:latest'.
    """
    for name in installed:
        if name == required:
            return True
        if name.startswith(f"{required}:"):
            return True
        # e.g. required=nomic-embed-text, installed=nomic-embed-text:latest
        if name.endswith(":latest") and name.removesuffix(":latest") == required:
            return True
    return False


def check_ollama() -> tuple[bool, str]:
    """Return (ok, message) for Ollama connectivity and required models."""
    models = _fetch_ollama_models()
    if models is None:
        return False, (
            "Ollama'ya bağlanılamıyor.\n"
            "   1. Container'ı başlatın: docker compose up -d ollama\n"
            "   2. Modelleri indirin: ./scripts/pull-models.sh"
        )

    required = [settings.ollama_llm_model, settings.ollama_embedding_model]
    missing = [m for m in required if not _is_model_installed(m, models)]

    if missing:
        lines = "\n".join(
            f"      docker exec corporate-rag-ollama ollama pull {m}" for m in missing
        )
        return False, (
            f"Eksik Ollama modelleri: {', '.join(missing)}\n"
            "   Hızlı çözüm: ./scripts/pull-models.sh\n"
            "   veya:\n"
            f"{lines}"
        )

    return True, "Ollama çalışıyor ve modeller hazır."


def check_qdrant() -> tuple[bool, str]:
    """Return (ok, message) for Qdrant connectivity."""
    url = f"http://{settings.qdrant_host}:{settings.qdrant_port}/collections"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            if response.status == 200:
                return True, "Qdrant çalışıyor."
    except urllib.error.URLError:
        pass
    except Exception as exc:
        return False, f"Qdrant kontrolü başarısız: {exc}"

    return False, (
        "Qdrant'a bağlanılamıyor.\n"
        "   Proje dizininde çalıştırın: docker compose up -d"
    )


def check_dependencies() -> list[str]:
    """Run all dependency checks; return list of error messages (empty if all ok)."""
    errors: list[str] = []

    ollama_ok, ollama_msg = check_ollama()
    if not ollama_ok:
        errors.append(ollama_msg)

    qdrant_ok, qdrant_msg = check_qdrant()
    if not qdrant_ok:
        errors.append(qdrant_msg)

    return errors

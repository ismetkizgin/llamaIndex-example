"""Pre-flight checks for Ollama and Qdrant before indexing or chat."""

import urllib.error
import urllib.request

from app.config import settings


def check_ollama() -> tuple[bool, str]:
    """Return (ok, message) for Ollama connectivity."""
    url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            if response.status == 200:
                return True, "Ollama çalışıyor."
    except urllib.error.URLError:
        pass
    except Exception as exc:
        return False, f"Ollama kontrolü başarısız: {exc}"

    return False, (
        "Ollama'ya bağlanılamıyor.\n"
        "   1. Container'ı başlatın: docker compose up -d ollama\n"
        "   2. Modelleri indirin: ./scripts/pull-models.sh\n"
        "      veya:\n"
        "      docker exec corporate-rag-ollama ollama pull llama3.1\n"
        "      docker exec corporate-rag-ollama ollama pull nomic-embed-text"
    )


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

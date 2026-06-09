"""Interactive terminal chat for the local RAG pipeline."""

import logging
import sys

from llama_index.core import VectorStoreIndex

from app.config import settings
from app.models.schemas import ChatResponse
from app.rag.health import check_dependencies
from app.rag.indexing import run_indexing
from app.rag.loaders import discover_files, ensure_data_directories
from app.rag.query_engine import run_query
from app.rag.vector_store import load_index_from_qdrant

logger = logging.getLogger(__name__)

BANNER = """
╔══════════════════════════════════════════════════════════╗
║         Corporate RAG — Lokal Bilgi Asistanı           ║
║         LlamaIndex + Ollama + Qdrant                     ║
╚══════════════════════════════════════════════════════════╝
"""

HELP_TEXT = """
Komutlar:
  /help              — Bu yardım mesajını göster
  /reindex           — data/ klasörünü yeniden indeksle
  /category <ad>     — Yalnızca belirtilen kategoride ara (ör. hr)
  /category          — Kategori filtresini kaldır
  /sources on|off    — Kaynak gösterimini aç/kapat
  /quit veya /exit   — Çıkış

Soru sormak için doğrudan yazmanız yeterli.
"""


class ConsoleChatApp:
    """Terminal-based chat loop over the indexed document corpus."""

    def __init__(self) -> None:
        self._index: VectorStoreIndex | None = None
        self._category: str | None = None
        self._show_sources = True

    def _print(self, text: str = "") -> None:
        print(text, flush=True)

    def _prepare_index(self) -> bool:
        """Load existing index or build one from data/. Returns False if unusable."""
        ensure_data_directories(settings.data_dir)
        discovered = discover_files(settings.data_dir)

        self._print(f"📁 Veri dizini: {settings.data_dir.resolve()}")
        self._print(f"📄 Bulunan doküman: {len(discovered)}")

        if discovered:
            categories = sorted({d["category"] for d in discovered})
            self._print(f"🏷️  Kategoriler: {', '.join(categories)}")
        else:
            self._print(
                "\n⚠️  Henüz doküman yok. data/ altına dosya ekleyin:\n"
                "   data/hr/policy.pdf\n"
                "   data/engineering/architecture.md\n"
            )

        existing = load_index_from_qdrant()
        if existing is not None:
            self._index = existing
            self._print("✅ Mevcut index Qdrant'tan yüklendi.\n")
            return True

        if not discovered:
            self._print("❌ Index yok ve indekslenecek doküman bulunamadı.\n")
            return False

        self._print("⏳ Index bulunamadı, dokümanlar indeksleniyor...\n")
        return self._run_reindex(silent_fail=False)

    def _check_deps(self) -> bool:
        errors = check_dependencies()
        if not errors:
            return True
        for err in errors:
            self._print(f"❌ {err}\n")
        return False

    def _run_reindex(self, silent_fail: bool = True) -> bool:
        if not self._check_deps():
            return False

        try:
            index, result = run_indexing()
            self._index = index
            self._print(
                f"✅ İndeksleme tamamlandı: "
                f"{result.documents_count} doküman, {result.nodes_count} chunk\n"
            )
            return True
        except ValueError as exc:
            self._print(f"❌ {exc}\n")
            return False
        except ConnectionError:
            self._print(
                "❌ Ollama'ya bağlanılamadı.\n"
                "   docker compose up -d ollama\n"
                "   ./scripts/pull-models.sh\n"
            )
            return False
        except Exception as exc:
            err = str(exc).lower()
            if "connect" in err and "ollama" in err:
                self._print(
                    "❌ Ollama'ya bağlanılamadı.\n"
                    "   docker compose up -d ollama\n"
                )
                return False
            self._print(f"❌ İndeksleme hatası: {exc}\n")
            if not silent_fail:
                logger.exception("Indexing failed")
            return False

    def _handle_command(self, user_input: str) -> bool:
        """Process slash commands. Returns True if input was a command."""
        cmd = user_input.strip().lower()

        if cmd in {"/quit", "/exit", "/q"}:
            self._print("\nGörüşmek üzere! 👋\n")
            sys.exit(0)

        if cmd == "/help":
            self._print(HELP_TEXT)
            return True

        if cmd == "/reindex":
            self._run_reindex(silent_fail=False)
            return True

        if cmd.startswith("/category"):
            parts = user_input.strip().split(maxsplit=1)
            if len(parts) == 1:
                self._category = None
                self._print("🏷️  Kategori filtresi kaldırıldı.\n")
            else:
                self._category = parts[1].strip()
                self._print(f"🏷️  Kategori filtresi: {self._category}\n")
            return True

        if cmd.startswith("/sources"):
            parts = user_input.strip().split(maxsplit=1)
            if len(parts) == 2 and parts[1].lower() == "off":
                self._show_sources = False
                self._print("📎 Kaynak gösterimi kapatıldı.\n")
            else:
                self._show_sources = True
                self._print("📎 Kaynak gösterimi açıldı.\n")
            return True

        return False

    def _print_response(self, response: ChatResponse) -> None:
        self._print("─" * 60)
        self._print("🤖 Asistan:\n")
        self._print(response.answer)
        self._print()

        if self._show_sources and response.sources:
            self._print("📎 Kaynaklar:")
            for src in response.sources:
                page = f", sayfa {src.page}" if src.page is not None else ""
                score = f", skor {src.score}" if src.score is not None else ""
                self._print(f"   • [{src.category}] {src.file}{page}{score}")
            self._print()

        self._print("─" * 60)

    def _ask(self, question: str) -> None:
        if self._index is None:
            self._print("❌ Index hazır değil. /reindex ile indekslemeyi deneyin.\n")
            return

        category_label = self._category or "tümü"
        self._print(f"⏳ Düşünüyorum... (kategori: {category_label})")

        if not self._check_deps():
            return

        try:
            response = run_query(
                self._index,
                question=question,
                category=self._category,
            )
            self._print_response(response)
        except Exception as exc:
            err = str(exc).lower()
            if "not found" in err and "pull" in err:
                self._print(
                    "\n❌ Ollama modeli bulunamadı. Modelleri indirin:\n"
                    "   ./scripts/pull-models.sh\n"
                )
                return
            if "killed" in err or "terminated" in err:
                self._print(
                    "\n❌ LLM bellek yetersizliği (OOM). Docker RAM'i yetmiyor.\n"
                    "   Çözümler:\n"
                    "   1. Daha küçük model: .env → OLLAMA_LLM_MODEL=llama3.2:3b\n"
                    "      docker exec corporate-rag-ollama ollama pull llama3.2:3b\n"
                    "   2. Docker Desktop → Settings → Resources → Memory ≥ 8 GB\n"
                    "   3. .env → OLLAMA_NUM_CTX=1024 ve FINAL_TOP_K=2\n"
                )
                return
            self._print(f"\n❌ Hata: {exc}\n")
            logger.exception("Query failed")

    def run(self) -> None:
        """Start the interactive chat session."""
        self._print(BANNER)

        dep_errors = check_dependencies()
        if dep_errors:
            self._print("⚠️  Bağımlılık kontrolü:\n")
            for err in dep_errors:
                for line in err.splitlines():
                    self._print(f"   {line}")
                self._print()

        if not self._prepare_index():
            self._print("Yine de chat'e girebilirsiniz; /reindex ile tekrar deneyin.")
            self._print("Çıkmak için /quit\n")

        self._print(HELP_TEXT)
        self._print("Sohbet başladı. Sorunuzu yazın.\n")

        while True:
            try:
                user_input = input("Siz: ").strip()
            except (EOFError, KeyboardInterrupt):
                self._print("\n\nGörüşmek üzere! 👋\n")
                break

            if not user_input:
                continue

            if user_input.startswith("/"):
                self._handle_command(user_input)
                continue

            self._ask(user_input)

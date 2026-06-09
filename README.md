# Corporate RAG — Lokal Kurumsal Bilgi Asistanı

LlamaIndex, Ollama ve Qdrant ile **tamamen lokal** çalışan bir Retrieval-Augmented Generation (RAG) uygulaması. Şirket içi dokümanlar `data/` klasöründe tutulur; kullanıcılar bu dokümanlara doğal dilde soru sorabilir.

> **Önemli:** `data/` klasörü `.gitignore` ile Git deposuna dahil edilmez. Kurumsal dokümanlar yalnızca yerel ortamınızda kalır.

---

## Proje Özeti

Bu proje, kurumsal dokümanlar üzerinde çalışan lokal bir bilgi asistanı sunar:

1. Dokümanlar `data/<kategori>/` altında organize edilir (ör. `hr`, `engineering`, `finance`).
2. LlamaIndex ile dosyalar yüklenir, parçalanır ve Ollama embedding modeli ile vektörlere dönüştürülür.
3. Vektörler Qdrant'ta saklanır.
4. Kullanıcı sorusu geldiğinde vektör araması, skor tabanlı reranking ve Ollama LLM ile yanıt üretilir.
5. Yanıtla birlikte kullanılan kaynak dosyalar `sources` alanında döndürülür.

**Teknoloji stack:** Python 3.12 · LlamaIndex · Ollama (`llama3.2:3b` + `nomic-embed-text`) · Qdrant

---

## Mimari Diyagram

```mermaid
flowchart LR
A[Documents in data/] --> B[LlamaIndex Loader]
B --> C[Chunking / Nodes]
C --> D[Ollama Embeddings]
D --> E[Qdrant Vector DB]
E --> F[Retriever]
F --> G[Reranker]
G --> H[Ollama LLM]
H --> I[Answer with Sources]
```

### Katmanlı mimari

```text
app/
├── console/          # Terminal chat arayüzü
├── rag/
│   ├── loaders/      # Document yükleme
│   ├── chunking/     # Node/chunk üretimi
│   ├── embeddings/   # Ollama embedding
│   ├── vector_store/ # Qdrant okuma/yazma
│   ├── retrievers/   # Vektör araması
│   ├── rerankers/    # Skor tabanlı reranking
│   ├── query_engine/ # LLM yanıt sentezi
│   └── indexing.py   # İndeksleme pipeline'ı
├── config/           # Merkezi ayar yönetimi
├── models/           # Veri modelleri
└── main.py           # Giriş noktası
```

---

## Neden OpenAI Yok?

| Avantaj | Açıklama |
|---------|----------|
| Veri gizliliği | Dokümanlar ve sorgular makine dışına çıkmaz |
| Maliyet | API ücreti yoktur |
| Lokal çalışma | İnternet bağlantısı olmadan (Ollama + Qdrant lokal) çalışır |
| Kurumsal uyum | Hassas şirket içi veriler için uygundur |

Tüm LLM ve embedding işlemleri **Ollama** üzerinden lokal olarak gerçekleştirilir.

---

## Docker ile Altyapı (Ollama + Qdrant)

Ollama ve Qdrant **Docker üzerinde** çalışır. Yerel makineye Ollama kurmanız gerekmez.

### 1. Container'ları başlatın

```bash
docker compose up -d
```

### 2. Ollama modellerini indirin

```bash
chmod +x scripts/pull-models.sh
./scripts/pull-models.sh
```

Manuel indirmek isterseniz:

```bash
docker exec corporate-rag-ollama ollama pull llama3.2:3b
docker exec corporate-rag-ollama ollama pull nomic-embed-text
```

### 3. Servislerin çalıştığını doğrulayın

```bash
curl http://localhost:11434/api/tags
docker exec corporate-rag-ollama ollama list
curl http://localhost:6333/collections
```

| Servis | Adres |
|--------|-------|
| Ollama API | [http://localhost:11434](http://localhost:11434) |
| Qdrant Dashboard | [http://localhost:6333/dashboard](http://localhost:6333/dashboard) |

> Modeller `./ollama_data` klasöründe kalıcı tutulur (Git'e dahil değil).

---

## Python Kurulumu

**macOS / Linux** (`python` komutu yoksa `python3` kullanın):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Ortam Değişkenleri

```bash
cp .env.example .env
```

| Değişken | Açıklama | Varsayılan |
|----------|----------|------------|
| `OLLAMA_BASE_URL` | Ollama API adresi | `http://localhost:11434` |
| `OLLAMA_LLM_MODEL` | LLM modeli | `llama3.2:3b` |
| `OLLAMA_EMBEDDING_MODEL` | Embedding modeli | `nomic-embed-text` |
| `OLLAMA_NUM_CTX` | Bağlam penceresi (RAM kullanımı) | `2048` |
| `QDRANT_HOST` | Qdrant host | `localhost` |
| `QDRANT_PORT` | Qdrant port | `6333` |
| `QDRANT_COLLECTION_NAME` | Koleksiyon adı | `corporate_rag` |
| `DATA_DIR` | Doküman dizini | `./data` |
| `CHUNK_SIZE` | Chunk boyutu | `512` |
| `CHUNK_OVERLAP` | Chunk örtüşmesi | `50` |
| `SIMILARITY_TOP_K` | İlk retrieval aday sayısı | `20` |
| `FINAL_TOP_K` | Rerank sonrası LLM'e giden chunk sayısı | `3` |

> **Docker bellek notu:** `llama3.1` (~5 GB) Docker'da OOM hatasına yol açabilir. Varsayılan `llama3.2:3b` (~2 GB) Docker Desktop için önerilir. Daha güçlü makinede `llama3.1` kullanılabilir.

---

## Uygulamayı Başlatma (Konsol Chat)

Sanal ortamı aktive ettikten sonra:

```bash
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
python3 -m app.main
```

Terminalde interaktif sohbet başlar. Sorunuzu yazın, Enter'a basın; asistan cevap verir.

**Konsol komutları:**

| Komut | Açıklama |
|-------|----------|
| `/help` | Yardım |
| `/reindex` | `data/` klasörünü yeniden indeksle |
| `/category hr` | Yalnızca `hr` kategorisinde ara |
| `/category` | Kategori filtresini kaldır |
| `/sources off` | Kaynak listesini gizle |
| `/quit` | Çıkış |

İlk açılışta index yoksa ve `data/` altında doküman varsa otomatik indeksleme yapılır.

---

## Veri Ekleme

Tüm indekslenecek dosyalar `data/` altında tutulmalıdır. Alt klasör adı otomatik olarak `category` metadata'sına yazılır.

```text
data/
├── hr/
│   └── annual-leave-policy.pdf
├── engineering/
│   └── architecture.md
└── finance/
    └── expense-policy.docx
```

**Desteklenen formatlar:** PDF, DOCX, TXT, Markdown (`.pdf`, `.docx`, `.txt`, `.md`)

Uygulama ilk çalıştırmada `data/` ve varsayılan kategori klasörlerini otomatik oluşturur.

> `data/` Git'e commit edilmez. Dokümanları sunucuya güvenli kanallarla (SFTP, volume mount vb.) aktarın.

---

## İndeksleme

Dokümanları `data/` altına ekledikten sonra uygulama ilk açılışta otomatik indeksler.

Mevcut oturumda yeniden indekslemek için konsolda:

```text
/reindex
```

İndeksleme sırasında loglanan süreler:
- Document loading
- Chunking
- Embedding + Qdrant write
- Toplam indeksleme süresi

---

## Soru Sorma

Konsol chat'te doğrudan sorunuzu yazmanız yeterli:

```text
Siz: Yıllık izin politikamız nedir?
🤖 Asistan:
   ...

📎 Kaynaklar:
   • [hr] annual-leave-policy.pdf, sayfa 1, skor 0.92
```

Belirli bir kategoride aramak için önce `/category hr` yazın, sonra sorunuzu sorun.

Sorgu sırasında loglanan süreler:
- Retrieval
- Reranking
- LLM response
- Toplam response süresi

---

## LlamaIndex Kavramları

| Kavram | Açıklama | Projede nerede? |
|--------|----------|-----------------|
| **Document** | Ham dosya içeriği ve metadata | `rag/loaders/document_loader.py` |
| **Node** | Document'tan üretilen chunk birimi | `rag/chunking/splitter.py` |
| **Chunking** | Büyük metinleri parçalara ayırma | `SentenceSplitter` — `rag/chunking/` |
| **Embedding** | Metni sayısal vektöre dönüştürme | `rag/embeddings/ollama_embeddings.py` |
| **Vector Store** | Vektörlerin kalıcı depolanması | `rag/vector_store/qdrant_store.py` |
| **Retriever** | Sorguya en yakın chunk'ları bulma | `rag/retrievers/vector_retriever.py` |
| **Query Engine** | Retrieval + LLM sentez pipeline'ı | `rag/query_engine/engine.py` |
| **Reranking** | Aday sonuçları yeniden sıralama | `rag/rerankers/score_reranker.py` |
| **Source Citation** | Yanıtta kullanılan kaynaklar | `sources` alanı — `engine.py` |

### Metadata alanları (her chunk)

| Alan | Kaynak |
|------|--------|
| `source_file` | Dosya adı |
| `category` | `data/` altındaki birinci seviye klasör |
| `created_at` | Dosya oluşturulma/değiştirilme zamanı (ISO 8601) |
| `page_number` | PDF sayfa numarası (varsa) |

---

## RAG Pipeline Detayı

```text
Documents
    ↓  load_documents()           — LlamaIndex Document oluşur
Nodes
    ↓  documents_to_nodes()       — SentenceSplitter ile chunk
Chunking
    ↓  index_nodes_to_qdrant()    — Ollama embedding + Qdrant yazma
Ollama Embeddings
    ↓
Qdrant Vector Store
    ↓  build_retriever()          — similarity_top_k=20
Retriever
    ↓  ScoreReranker              — skor sıralaması, final_top_k=5
Reranker
    ↓  get_response_synthesizer() — Ollama LLM context sentezi
Ollama LLM
    ↓
Answer with Sources
```

### Reranker tasarımı

Mevcut `ScoreReranker` bulut servisi kullanmadan skor sıralaması yapar. Modül ayrı tutulmuştur; ileride `bge-reranker` gibi lokal bir cross-encoder modeli `build_reranker()` factory'sine eklenebilir.

---

## Sorun Giderme

### `llama-server process has terminated: signal: killed`

Docker'da RAM yetersizliği (OOM). Çözümler:

1. `.env` içinde daha küçük model kullanın: `OLLAMA_LLM_MODEL=llama3.2:3b`
2. Docker Desktop → Settings → Resources → Memory en az **8 GB**
3. Bağlamı küçültün: `OLLAMA_NUM_CTX=1024`, `FINAL_TOP_K=2`

---

## Geliştirme Notları

Bu proje **eğitim ve sunum** amaçlı hazırlanmıştır. Amaç, LlamaIndex'in temel mimarisini ve kurumsal RAG geliştirme süreçlerini somut, lokal ve gizlilik dostu bir örnekle göstermektir.

Üretim ortamına taşırken düşünülmesi gerekenler:
- Kimlik doğrulama ve yetkilendirme
- Incremental indexing (yalnızca yeni/değişen dosyalar)
- Dedicated reranker modeli
- Observability (structured logging, tracing)
- Ollama model boyutu ve donanım kapasitesi planlaması

---

## Proje Yapısı

```text
project-root/
├── app/
│   ├── console/          # Terminal chat
│   ├── rag/
│   │   ├── loaders/
│   │   ├── chunking/
│   │   ├── embeddings/
│   │   ├── vector_store/
│   │   ├── retrievers/
│   │   ├── rerankers/
│   │   ├── query_engine/
│   │   └── indexing.py
│   ├── config/
│   ├── models/
│   └── main.py
├── data/                 # Git'e dahil değil
├── ollama_data/          # Ollama modelleri (Git'e dahil değil)
├── qdrant_storage/       # Git'e dahil değil
├── scripts/
│   └── pull-models.sh    # Ollama model indirme
├── docker-compose.yml
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

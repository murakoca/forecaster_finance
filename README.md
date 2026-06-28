# Inference Budget Evaluator (IBE) — Endüstriyel Sürüm

LLM modellerini **maliyet, süre ve kaynak kullanımı** ekseninde karşılaştıran;
gerçek **Ollama** entegrasyonu, kalıcı veritabanı, LLM-as-judge kalite
değerlendirmesi, gözlemlenebilirlik ve Docker tabanlı dağıtım ile donatılmış
üretime hazır FastAPI servisi.

Bu sürüm, orijinal MVP'nin (mock LLM sağlayıcı + in-memory depo) üzerine inşa
edilmiş, hexagonal/clean architecture'ı koruyarak şu eksenlerde
**endüstriyelleştirilmiştir**:

| Alan | MVP | Endüstriyel Sürüm |
|---|---|---|
| LLM sağlayıcı | `MockLLMProvider` (rastgele simülasyon) | `OllamaLLMProvider` — gerçek `/api/generate` çağrısı, gerçek token sayımı |
| Kalite skoru | Rastgele formül | `OllamaQualityJudge` (LLM-as-judge) + `HeuristicQualityJudge` (yedek) |
| Depo | `InMemoryRunResultRepository` | `SQLAlchemyRunResultRepository` (SQLite ⇄ PostgreSQL, tek satır değişiklik) |
| Yapılandırma | Sabit `Settings` | `.env` tabanlı, tüm ortamlar için (`pydantic-settings`) |
| Hata yönetimi | Yok | Tip güvenli domain exception'ları + merkezi HTTP handler'lar |
| Eşzamanlılık kontrolü | Yok | `asyncio.Semaphore` ile Ollama'ya giden istek sayısı sınırlı |
| Retry | Sahte (rastgele) | Gerçek HTTP hata/timeout durumunda otomatik yeniden deneme |
| Güvenlik | Yok | Opsiyonel API Key + rate limiting |
| Gözlemlenebilirlik | Yok | `/metrics` (Prometheus), `/health`, yapılandırılmış JSON loglama |
| Test | Yok | Unit + integration testler (`pytest`, `respx` ile Ollama mock'lama) |
| Dağıtım | `uvicorn --reload` | Multi-stage `Dockerfile` + `docker-compose.yml` (Ollama + PostgreSQL dahil) |

---

## Mimari

```
ibe/
├── core/domain/          # İş kuralları — hiçbir dış bağımlılık yok (framework-agnostic)
│   ├── entities.py       # Model, Task, InferenceBudget, RunResult, ComputeCurve
│   ├── value_objects.py  # TokenCount, Cost, Duration, QualityScore, RetryCount
│   ├── ports.py          # LLMProviderPort, QualityJudgePort, RunResultRepositoryPort
│   ├── services.py       # ElasticityAnalyzer
│   └── exceptions.py     # Tip güvenli domain hataları
│
├── adapters/             # Portların gerçek implementasyonları
│   ├── ollama_provider.py        # OllamaLLMProvider, OllamaQualityJudge, HeuristicQualityJudge
│   ├── sqlalchemy_repository.py  # SQLite/PostgreSQL repository
│   ├── in_memory_repository.py   # Test/demo amaçlı
│   └── metrics.py                # Prometheus metrik tanımları
│
├── use_cases/            # Uygulama mantığı — sadece portlar üzerinden çalışır
│   ├── run_evaluation.py
│   ├── generate_elasticity_curve.py
│   ├── optimize_budget.py
│   └── dashboard.py
│
├── infrastructure/       # Çapraz kesen ilgiler (cross-cutting concerns)
│   ├── config.py         # .env tabanlı Settings
│   ├── db.py              # SQLAlchemy async engine/session
│   ├── logging_setup.py  # Yapılandırılmış loglama
│   └── di_container.py   # Bağımlılık enjeksiyonu
│
├── presentation/api/     # HTTP katmanı
│   ├── routes.py
│   ├── schemas.py        # Pydantic doğrulama şemaları
│   ├── error_handlers.py # Domain hatası → HTTP status eşlemesi
│   └── security.py       # API Key + rate limiting
│
├── tests/
│   ├── unit/             # Domain mantığı (dış bağımlılık yok)
│   └── integration/      # Use case + API + Ollama mock testleri
│
├── main.py               # FastAPI giriş noktası (lifespan, CORS, /metrics)
├── requirements.txt
├── Dockerfile             # Multi-stage build
├── docker-compose.yml     # app + ollama + postgres
└── .env.example
```

**Bağımlılık yönü her zaman içe doğrudur:** `presentation → use_cases → core/domain ← adapters ← infrastructure`.
`core/domain` hiçbir zaman FastAPI, SQLAlchemy veya httpx'i import etmez — bu sayede
Ollama yerine başka bir sağlayıcıya geçmek tek bir adapter dosyası yazmaktan ibarettir.

---

## Hızlı Başlangıç

### Seçenek A — Docker Compose (önerilen, tek komut)

```bash
cp .env.example .env
docker compose up --build
```

Bu komut sırasıyla:
1. Ollama konteynerini başlatır ve `llama3.1` modelini otomatik çeker (`ollama-pull` servisi),
2. PostgreSQL'i ayağa kaldırır,
3. FastAPI uygulamasını `http://localhost:8000` üzerinde başlatır.

> İlk açılışta model indirme (birkaç GB) zaman alabilir; `docker compose logs -f ollama-pull` ile takip edebilirsiniz.

### Seçenek B — Lokal geliştirme (Ollama'yı host'ta çalıştırarak)

```bash
# 1) Ollama'yı kurun ve modeli çekin: https://ollama.com/download
ollama pull llama3.1

# 2) Python bağımlılıklarını kurun
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 3) .env dosyasını oluşturun
cp .env.example .env
# DATABASE_URL=sqlite+aiosqlite:///./ibe.db (varsayılan, değiştirmenize gerek yok)

# 4) Çalıştırın
uvicorn main:app --reload
```

API dokümantasyonu: `http://localhost:8000/docs`

### Doğrulama (smoke test)

```bash
./scripts/smoke_test.sh
```

---

## API Uç Noktaları

Tüm endpoint'ler `/api/v1` öneki ile sunulur (bkz. `API_PREFIX` ayarı).

| Method | Yol | Açıklama |
|---|---|---|
| GET | `/health` | Servis ve Ollama erişilebilirlik durumu (auth gerektirmez) |
| GET | `/models` | Ollama'da yüklü modellerin listesi |
| POST | `/evaluate` | Tek bir görevi belirtilen modelde, bütçe sınırları içinde çalıştırır |
| POST | `/curves` | Farklı bütçe seviyelerinde çalıştırarak bütçe-kalite eğrisi üretir |
| POST | `/optimize` | Hedef kalite skoruna ulaşacak en düşük bütçeyi önerir |
| GET | `/dashboard` | Tüm modeller için karşılaştırmalı KPI özeti |
| GET | `/metrics` | Prometheus metrikleri (kök seviyede, prefix'siz) |

### Örnek: `/evaluate`

```bash
curl -X POST http://localhost:8000/api/v1/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "task_id": "ozet-1",
    "prompt": "Aşağıdaki paragrafı 2 cümleyle özetle: ...",
    "model_name": "llama3.1",
    "input_tokens": 200,
    "output_tokens": 300,
    "max_retries": 2
  }'
```

Yanıt, gerçek Ollama'dan dönen token sayıları, gerçek süre ve LLM-as-judge
tarafından üretilen kalite skoru + gerekçesini içerir.

---

## Yapılandırma (`.env`)

Tüm ayarlar `infrastructure/config.py` üzerinden `pydantic-settings` ile okunur.
Önemli değişkenler:

- `OLLAMA_BASE_URL` — Docker Compose içinde `http://ollama:11434`, lokal'de `http://localhost:11434`
- `OLLAMA_ENABLE_JUDGE` — `false` yapılırsa, ek bir LLM çağrısı yapmadan hızlı heuristik skor kullanılır
- `DATABASE_URL` — SQLite veya PostgreSQL arasında geçiş (tek satır)
- `API_KEY` — ayarlanırsa, korumalı endpoint'ler `X-API-Key` header'ı ister
- `RATE_LIMIT_PER_MINUTE` — IP başına dakikalık istek sınırı

Tüm seçenekler için `.env.example` dosyasına bakın.

---

## PostgreSQL'e Geçiş

Varsayılan SQLite'tan PostgreSQL'e geçmek tek satırdır:

```bash
# .env içinde
DATABASE_URL=postgresql+asyncpg://ibe_user:ibe_pass@localhost:5432/ibe
```

`docker-compose.yml` zaten PostgreSQL'i içerir ve `app` servisi varsayılan olarak
ona bağlanır. Tablo şeması ilk açılışta otomatik oluşturulur (`infrastructure/db.py::init_db`);
üretimde şema değişiklikleri için Alembic migration'larına geçilmesi önerilir.

---

## Test

```bash
pip install -r requirements.txt
pytest --cov=. --cov-report=term-missing
```

- `tests/unit/` — domain mantığı, hiçbir dış bağımlılık (Ollama, DB) gerektirmez.
- `tests/integration/` — use case'ler (in-memory repo + sahte provider) ve Ollama
  adaptörü `respx` ile HTTP seviyesinde mock'lanarak test edilir; gerçek Ollama
  sunucusuna ihtiyaç yoktur.

---

## Gözlemlenebilirlik

- **`/health`**: Ollama'ya gerçek bir `/api/tags` isteği atarak erişilebilirliği doğrular.
- **`/metrics`**: Prometheus formatında — istek sayıları, süre/maliyet/kalite histogramları,
  sağlayıcı hata sayaçları (`ibe_evaluation_requests_total`, `ibe_evaluation_duration_seconds`,
  `ibe_llm_provider_errors_total` vb.)
- **Loglama**: `LOG_FORMAT=json` ile prod ortamlarında tek satır JSON log (ELK/Loki/CloudWatch uyumlu).

---

## Üretime Geçiş Notları

- **Alembic**: Şema değişiklikleri için `init_db()` yerine migration'lara geçin.
- **Redis tabanlı rate limiting**: Çoklu instance/pod dağıtımında, `presentation/api/security.py`
  içindeki bellek-içi limiter'ı Redis backend'li bir çözümle (örn. `slowapi`) değiştirin.
- **GPU**: `docker-compose.yml` içinde NVIDIA Container Toolkit kuruluysa GPU rezervasyon
  bloğunu yorumdan çıkarın.
- **Gerçek maliyet hesabı**: Lokal Ollama'da maliyet genelde 0'dır; yönetilen/uzak bir Ollama
  uç noktası ücretlendiriyorsa `OllamaLLMProvider(cost_per_1k_input_tokens=..., cost_per_1k_output_tokens=...)`
  parametrelerini doldurun.
- **Çoklu sağlayıcı**: Yeni bir `LLMProviderPort` implementasyonu yazıp `di_container.py`'de
  enjekte ederek (örn. vLLM, OpenAI-uyumlu uç nokta) sağlayıcı değiştirilebilir; domain ve
  use case katmanlarında hiçbir değişiklik gerekmez.

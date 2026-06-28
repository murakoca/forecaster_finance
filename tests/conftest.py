import os
import sys

# Proje kökünü import path'ine ekle (main.py, core/, adapters/ vb. modüller için)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Testler her zaman SQLite + judge kapalı (heuristic) ile çalışsın;
# gerçek Ollama'ya bağımlı olmasın.
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("OLLAMA_ENABLE_JUDGE", "false")
os.environ.setdefault("ENVIRONMENT", "development")

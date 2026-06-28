import subprocess
import time
import webbrowser
import sys
from pathlib import Path
import socket

PROJECT_DIR = Path(__file__).parent.resolve()
API_PORT = 8001
PANEL_PORT = 8501


def is_port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def run_in_window(title, *cmd_parts):
    if sys.platform == "win32":
        full_cmd = [
            "cmd", "/k",
            "cd", "/d", str(PROJECT_DIR),
            "&&",
            *cmd_parts
        ]
        subprocess.Popen(
            full_cmd,
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
    else:
        subprocess.Popen(" ".join(cmd_parts), shell=True, cwd=str(PROJECT_DIR))
    print(f"✅ {title} başlatıldı")


def main():
    python_exe = sys.executable

    print("=" * 50)
    print("  Inference Budget Evaluator v1.0")
    print("=" * 50)

    print("[1/2] API Sunucusu başlatılıyor...")
    run_in_window(
        "API Sunucusu",
        python_exe, "-m", "uvicorn", "main:app",
        "--host", "0.0.0.0", "--port", str(API_PORT)
    )

    print("      API hazır olana kadar bekleniyor...")
    for i in range(30):
        if is_port_open(API_PORT):
            print("      API hazır.")
            break
        time.sleep(1)
    else:
        print("❌ API 30 saniyede başlamadı! Lütfen ayrı penceredeki hata mesajını kontrol edin.")
        print("   Panel başlatılmayacak.")
        input("Çıkmak için Enter'a basın...")
        sys.exit(1)

    print("[2/2] Dashboard Paneli başlatılıyor...")
    run_in_window(
        "Streamlit Panel",
        python_exe, "-m", "streamlit", "run", "frontend/app.py",
        "--server.port", str(PANEL_PORT)
    )

    print("\n" + "=" * 50)
    print(f"  API   : http://localhost:{API_PORT}/docs")
    print(f"  Panel : http://localhost:{PANEL_PORT}")
    print("=" * 50)

    webbrowser.open(f"http://localhost:{PANEL_PORT}")
    print("\nBu pencereyi kapatabilirsiniz, servisler çalışıyor.")


if __name__ == "__main__":
    main()
"""
Vigitra local launcher: Waitress web app + UDP DNS proxy.
"""

import os
import sys
import threading
import time

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def run_api():
    from waitress import serve
    from app import app

    host = os.getenv("VIGITRA_HOST", "127.0.0.1")
    port = int(os.getenv("VIGITRA_PORT", "5000"))
    threads = int(os.getenv("VIGITRA_WEB_THREADS", "12"))

    print("[SYSTEM] Starting Vigitra API Server (Waitress)...")
    print(f" -> Dashboard: http://{host}:{port}")
    serve(app, host=host, port=port, threads=threads)


def run_dns():
    print("[SYSTEM] Starting Vigitra DNS Proxy Server...")
    from dns_server import run_dns_server
    run_dns_server()


if __name__ == "__main__":
    try:
        import waitress  # noqa: F401
    except ImportError:
        print("[ERROR] Waitress missing. Run: python -m pip install -r requirements.txt")
        sys.exit(1)

    print("=" * 65)
    print("      VIGITRA DNS SECURITY PROTOTYPE")
    print("=" * 65)

    api_thread = threading.Thread(target=run_api, daemon=True)
    dns_thread = threading.Thread(target=run_dns, daemon=True)
    api_thread.start()
    time.sleep(2)
    dns_thread.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[SYSTEM] Shutting down Vigitra...")
        sys.exit(0)

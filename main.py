"""
Entry point utama: training model lalu jalankan API.
"""
import argparse
import uvicorn

from src.train import train_model
from src.api import app


def main():
    parser = argparse.ArgumentParser(description="House Price MLOps Pipeline")
    parser.add_argument(
        "--mode",
        choices=["train", "serve", "all"],
        default="all",
        help="Mode: train (training saja), serve (API saja), all (train lalu serve)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="API host")
    parser.add_argument("--port", type=int, default=8000, help="API port")

    args = parser.parse_args()

    if args.mode in ("train", "all"):
        print("🚀 Memulai training model...")
        model, metrics = train_model()
        print("✅ Training selesai!")

    if args.mode in ("serve", "all"):
        print(f"🌐 Menjalankan API di http://{args.host}:{args.port}")
        print(f"📖 Dokumentasi: http://localhost:{args.port}/docs")
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

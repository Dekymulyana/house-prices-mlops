import argparse
import uvicorn

from src.train import train_model
from src.api import app


def main():
    parser = argparse.ArgumentParser(description="House Price MLOps Pipeline")
    parser.add_argument("--mode", choices=["train", "serve", "all"], default="all")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.mode in ("train", "all"):
        print("Mulai training model...")
        model, metrics = train_model()
        print("Training selesai!")

    if args.mode in ("serve", "all"):
        print(f"API jalan di http://{args.host}:{args.port}")
        print(f"Docs: http://localhost:{args.port}/docs")
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

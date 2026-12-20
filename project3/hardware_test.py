"""Load a model with different num_ctx values and show where Ollama puts it (CPU or GPU)."""
import argparse
import json
import subprocess
import urllib.request

OLLAMA = "http://localhost:11434"


def post(path, payload):
    """Send a JSON request to Ollama and return the JSON answer."""
    request = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=1800) as response:
        return json.loads(response.read().decode("utf-8"))


def show(command):
    """Run a command and print its output."""
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        print(result.stdout.strip() or result.stderr.strip())
    except FileNotFoundError:
        print(f"({command[0]} not found)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--ctx", type=int, nargs="+",
                        default=[2048, 4096, 8192, 16384, 32768])
    args = parser.parse_args()

    print("Start (no other model should be loaded):")
    show(["ollama", "ps"])

    for num_ctx in args.ctx:
        # Unload the model, so that it is loaded again with the new num_ctx.
        post("/api/generate", {"model": args.model, "keep_alive": 0, "stream": False})
        answer = post("/api/generate", {
            "model": args.model,
            "prompt": "Write one sentence about the sea.",
            "stream": False,
            "keep_alive": "10m",
            "options": {"num_ctx": num_ctx, "num_predict": 64,
                        "temperature": 0, "seed": 42},
        })
        seconds = max(answer.get("eval_duration", 0), 1) / 1e9
        print(f"\n=== num_ctx = {num_ctx} ===")
        show(["ollama", "ps"])
        show(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"])
        print(f"Generation speed: {answer.get('eval_count', 0) / seconds:.1f} tokens/s")

    post("/api/generate", {"model": args.model, "keep_alive": 0, "stream": False})
    print("\nModel unloaded.")


if __name__ == "__main__":
    main()
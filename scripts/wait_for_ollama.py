#!/usr/bin/env python
"""Block until Ollama API is ready."""

import os
import sys
import time

import httpx

url = (sys.argv[1] if len(sys.argv) > 1 else os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
model = os.getenv("OLLAMA_MODEL", "llama3.2")
timeout = int(os.getenv("OLLAMA_WAIT_SECONDS", "300"))

print(f"Waiting for Ollama at {url} (up to {timeout}s)...")
start = time.time()
while time.time() - start < timeout:
    try:
        r = httpx.get(f"{url}/api/tags", timeout=5)
        if r.status_code == 200:
            print("Ollama is ready.")
            # Ensure model exists
            models = [m.get("name", "") for m in r.json().get("models", [])]
            if any(model in m for m in models):
                print(f"Model {model} available.")
                sys.exit(0)
            print(f"Ollama up but {model} not pulled yet. Run: ollama pull {model}")
            sys.exit(0)
    except Exception:
        pass
    time.sleep(3)
print("Timeout waiting for Ollama.")
sys.exit(1)

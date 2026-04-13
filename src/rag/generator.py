from __future__ import annotations
from typing import Optional
import requests

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL


def generate_with_ollama(prompt: str, model: Optional[str] = None) -> str:
    model_name = model or OLLAMA_MODEL

    url = f"{OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
    }

    response = requests.post(url, json=payload, timeout=300)
    response.raise_for_status()

    data = response.json()
    return data.get("response", "").strip()


if __name__ == "__main__":
    test_prompt = "Explain what a budget is in simple terms."
    answer = generate_with_ollama(test_prompt)
    print(answer)
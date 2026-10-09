"""Test an OpenRouter API key without storing it in the source code."""

from __future__ import annotations

import getpass
import json
import os
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE_URL = "https://openrouter.ai/api/v1"
MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")


def load_dotenv(path: str) -> None:
    """Load simple KEY=VALUE entries without requiring an extra package."""

    dotenv_path = os.path.join(os.path.dirname(__file__), path)
    if not os.path.exists(dotenv_path):
        return

    with open(dotenv_path, encoding="utf-8") as dotenv_file:
        for raw_line in dotenv_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            value = value.strip().strip("\"'")
            os.environ.setdefault(name, value)


def get_api_key() -> str:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if api_key:
        return api_key
    return getpass.getpass("OpenRouter API key: ").strip()


def request_json(path: str, api_key: str, payload: dict | None = None) -> dict:
    body = None
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "OpenRouter key test",
    }
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")

    request = Request(
        f"{BASE_URL}{path}",
        data=body,
        headers=headers,
        method="POST" if body is not None else "GET",
    )
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    load_dotenv(".env")
    api_key = get_api_key()
    if not api_key:
        print("No API key was provided.", file=sys.stderr)
        return 2

    try:
        models_response = request_json("/models", api_key)
        model_ids = [model.get("id") for model in models_response.get("data", [])]
        print(f"Authentication OK. OpenRouter returned {len(model_ids)} models.")

        if MODEL not in model_ids:
            print(f"Warning: configured model '{MODEL}' was not found in /models.")

        chat_response = request_json(
            "/chat/completions",
            api_key,
            {
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": "Reply with exactly: OpenRouter OK"}
                ],
                "max_tokens": 20,
            },
        )
        message = chat_response["choices"][0]["message"]["content"]
        print(f"Chat completion OK ({MODEL}): {message}")
        return 0
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        print(f"OpenRouter HTTP {error.code}: {details}", file=sys.stderr)
        return 1
    except URLError as error:
        print(f"Network error: {error.reason}", file=sys.stderr)
        return 1
    except (KeyError, IndexError, json.JSONDecodeError) as error:
        print(f"Unexpected OpenRouter response: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
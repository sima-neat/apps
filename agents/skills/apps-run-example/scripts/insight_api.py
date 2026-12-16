"""Call the HTTPS API of Insight."""

from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.request
from typing import Any

from bundle import UsageError

# Insight serves a self-signed certificate.
_CONTEXT = ssl._create_unverified_context()


def call(insight: str, path: str, body: dict[str, Any] | None = None, timeout: float = 30) -> str:
    request = urllib.request.Request(insight.rstrip("/") + path)
    if body is not None:
        request.data = json.dumps(body).encode()
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, context=_CONTEXT, timeout=timeout) as response:
            return response.read().decode()
    except urllib.error.HTTPError as error:
        raise UsageError(f"Insight {path}: HTTP {error.code} {error.read().decode()}") from None
    except OSError as error:
        raise UsageError(f"Insight does not answer at {insight}: {error}") from None


def call_json(insight: str, path: str, body: dict[str, Any] | None = None) -> Any:
    return json.loads(call(insight, path, body))

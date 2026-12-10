"""Read the local teacher gateway configuration on each invocation."""

from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path
import re
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GATEWAY_CONFIG = ROOT / "docs/API-DUT.json"
DEFAULT_MODEL = "Qwen3-235B-A22B"
DEFAULT_CONCURRENCY = 2


@dataclass(frozen=True)
class TeacherConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    concurrency: int = DEFAULT_CONCURRENCY
    timeout_sec: float = 120
    disable_thinking: bool = True
    endpoint: str | None = None


def load_teacher_config(path=DEFAULT_GATEWAY_CONFIG, *, model=None, concurrency=None):
    path = Path(path)
    try:
        values = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ValueError(f"Teacher gateway configuration file is missing: {path}") from None
    except (ValueError, UnicodeError):
        raise ValueError(f"Teacher gateway configuration is not valid JSON: {path}") from None
    if not isinstance(values, dict):
        raise ValueError("Teacher gateway configuration must be a JSON object.")
    missing = [key for key in ("baseurl", "API-key")
               if not isinstance(values.get(key), str) or not values[key].strip()]
    if missing:
        raise ValueError(f"Missing or empty gateway configuration fields in {path.name}: {', '.join(missing)}")

    base_url = values["baseurl"].strip().rstrip("/")
    url = urlsplit(base_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("Gateway baseurl must be an HTTP(S) URL without credentials, query or fragment.")

    endpoint = values.get("endpoint")
    if endpoint is not None:
        if not isinstance(endpoint, str):
            raise ValueError("Gateway endpoint must be a path or URL.")
        route = urlsplit(endpoint.strip())
        if (not route.path.startswith("/") or route.query or route.fragment
                or route.scheme not in {"", "openai", url.scheme}
                or route.netloc not in {"", url.netloc}):
            raise ValueError("Gateway endpoint must use the same origin as baseurl.")
        endpoint = urlunsplit((url.scheme, url.netloc, route.path, "", ""))

    try:
        workers = int(values.get("concurrency", DEFAULT_CONCURRENCY)) if concurrency is None else concurrency
        timeout = float(values.get("timeout_sec", 120))
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Gateway concurrency and timeout_sec must be positive numbers.") from None
    if workers < 1 or not isfinite(timeout) or timeout <= 0:
        raise ValueError("Gateway concurrency and timeout_sec must be positive.")
    disable = values.get("disable_thinking", True)
    if not isinstance(disable, bool):
        raise ValueError("Gateway disable_thinking must be a JSON boolean.")

    configured = values.get("modelname", "")
    candidates = re.split(r"[\\,]+", configured) if isinstance(configured, str) else []
    candidates = [item.strip() for item in candidates if item.strip()]
    default = DEFAULT_MODEL if not candidates or DEFAULT_MODEL in candidates else candidates[0]
    return TeacherConfig(base_url, values["API-key"].strip(), model or default,
                         workers, timeout, disable, endpoint)

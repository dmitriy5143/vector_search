"""Optional sparse-only query expansion. Both enabled modes use a chat API."""

import json

import httpx

from src.core.config import settings


def _extract_terms_from_text(text: str, max_terms: int) -> list[str]:
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("terms"), list):
        return []
    by_key = {}
    for value in data["terms"]:
        if isinstance(value, str) and 2 <= len(value.strip()) <= 64:
            term = value.strip()
            by_key.setdefault(term.casefold(), term)
        if len(by_key) >= max_terms:
            break
    return list(by_key.values())


class QueryExpander:
    def __init__(self):
        self.cfg = settings.query_expansion

    async def expand(self, query: str) -> list[str]:
        cfg = self.cfg
        if cfg.provider == "none":
            return []
        local = cfg.provider == "local"
        base = httpx.URL(cfg.base_url)
        if local and base.host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("Local query expansion requires a loopback URL")
        prompt = (
            f"Подбери до {cfg.max_terms} синонимов и терминов для поиска по запросу. "
            'Сохрани язык запроса. Верни только JSON вида {"terms":["термин"]}.'
        )
        payload = {
            "model": cfg.model,
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": query}],
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "max_tokens": cfg.max_tokens,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key and not local else {}
        async with httpx.AsyncClient(
            timeout=60,
            proxy=None if local else settings.proxy_url,
            trust_env=not local,
        ) as client:
            response = await client.post(
                cfg.base_url.rstrip("/") + "/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return _extract_terms_from_text(content, cfg.max_terms)

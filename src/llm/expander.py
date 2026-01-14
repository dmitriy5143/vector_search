import asyncio
import json
import logging
from typing import List, Optional

import httpx
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from src.core.config import settings

_log = logging.getLogger(__name__)

_global_http_client: Optional[httpx.AsyncClient] = None
_http_lock = asyncio.Lock()

async def _get_http_client(timeout: float = 60.0) -> httpx.AsyncClient:
    global _global_http_client
    if _global_http_client is None or _global_http_client.is_closed:
        async with _http_lock:
            if _global_http_client is None or _global_http_client.is_closed:
                _global_http_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(timeout, connect=30.0),
                    limits=httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=60.0),
                    proxy=settings.proxy_url,
                )
    return _global_http_client

_local_pipe = None
_local_lock = asyncio.Lock()
_local_tokenizer: Optional[AutoTokenizer] = None

async def _get_local_pipeline():
    global _local_pipe, _local_tokenizer
    if _local_pipe is None:
        async with _local_lock:
            if _local_pipe is None:
                model_id = settings.query_expansion.model
                _log.info("Loading local LLM for query expansion: %s", model_id)
                tok = AutoTokenizer.from_pretrained(model_id)
                mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
                _local_tokenizer = tok
                _local_pipe = pipeline(
                    "text-generation",
                    model=mdl,
                    tokenizer=tok,
                    device_map="auto",
                )
                _log.info("Local LLM loaded")
    return _local_pipe, _local_tokenizer

def _build_russian_prompt(query: str, max_terms: int) -> List[dict]:
    system = (
        "Ты — эксперт по расширению поисковых запросов. "
        "Твоя задача — сгенерировать как можно больше релевантных терминов для улучшения полнотекстового поиска (BM25), "
        "включая на русском и английском языках. "
        "Формат выхода строго: один JSON-объект без пояснений и кавычек-кавычек, вида: "
        '{"terms": ["термин1", "термин2", "..."]}. '
        "Только JSON, без дополнительного текста, комментариев или форматирования."
    )
    user = (
        "Исходный запрос:\n"
        f"{query}\n\n"
        "Сгенерируй до {max_terms} разнообразных терминов (1–4 слова каждый), которые повысят полноту поиска. "
        "Что нужно включить:\n"
        "- Синонимы, переформулировки, разговорные варианты.\n"
        "- Морфологические формы (ед./мн. число, падежи), глагольные формы.\n"
        "- Аббревиатуры и их расшифровки, общие сокращения.\n"
        "- Транслитерации и английские эквиваленты ключевых терминов.\n"
        "- Доменные/профессиональные термины и устойчивые словосочетания.\n"
        "- Варианты написания и частые опечатки.\n\n"
        "Требования:\n"
        "- Термины должны быть релевантны исходному запросу и потенциальным документам.\n"
        "- Избегай стоп-слов и общих слов («и», «в», «как», «что», «overview» и т. п.).\n"
        "- Не повторяй одинаковые или почти одинаковые термины.\n"
        "- Возвращай только JSON: {\"terms\": [\"...\"]} и ничего больше.\n"
    ).replace("{max_terms}", str(max_terms))
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def _extract_terms_from_text(text: str, max_terms: int) -> List[str]:
    # Try strict JSON first
    try:
        data = json.loads(text)
        terms = data.get("terms", [])
        if isinstance(terms, list):
            return _sanitize_terms(terms, max_terms)
    except Exception:
        pass
    # Try to find JSON inside text
    if "{" in text and "}" in text:
        try:
            candidate = text[text.index("{"): text.rindex("}") + 1]
            data = json.loads(candidate)
            terms = data.get("terms", [])
            if isinstance(terms, list):
                return _sanitize_terms(terms, max_terms)
        except Exception:
            pass
    # Fallback: split by separators
    terms = []
    for sep in ["\n", ";", ","]:
        parts = [p.strip() for p in text.split(sep)]
        terms.extend(parts)
    return _sanitize_terms(terms, max_terms)

def _sanitize_terms(terms: List[str], max_terms: int) -> List[str]:
    out = []
    seen = set()
    for t in terms:
        if not isinstance(t, str):
            continue
        s = t.strip().strip('"').strip("'")
        if not s:
            continue
        # Filter too long or too short
        if len(s) < 2 or len(s) > 64:
            continue
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= max_terms:
            break
    return out

class QueryExpander:
    def __init__(self):
        self.cfg = settings.query_expansion

    async def warmup(self) -> None:
        """Download/load local LLM ahead of time (useful on first start)."""
        provider = self.cfg.provider.lower().strip()
        if provider != "local":
            return
        await _get_local_pipeline()

    async def expand(self, query: str) -> List[str]:
        provider = self.cfg.provider.lower().strip()
        if provider == "none":
            return []
        msgs = _build_russian_prompt(query, self.cfg.max_terms)
        if provider == "api":
            return await self._expand_via_api(msgs)
        elif provider == "local":
            return await self._expand_via_local(msgs)
        else:
            _log.warning("Unknown QUERY_EXPANSION_PROVIDER=%s, fallback to none", provider)
            return []

    async def _expand_via_api(self, messages: List[dict]) -> List[str]:
        client = await _get_http_client()
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/rag-service",
        }
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "max_tokens": self.cfg.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if not self.cfg.api_key:
            _log.warning("QE_API_KEY/OPENROUTER_API_KEY not set; API expansion will likely fail")

        resp = await client.post(f"{self.cfg.base_url}/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        terms = _extract_terms_from_text(content, self.cfg.max_terms)
        _log.info("LLM expansion (api): generated %d terms", len(terms))
        return terms

    async def _expand_via_local(self, messages: List[dict]) -> List[str]:
        pipe, tok = await _get_local_pipeline()
        # Try chat template if available
        prompt: str
        if hasattr(tok, "apply_chat_template"):
            try:
                prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                # Fallback to simple concatenation
                prompt = self._simple_prompt(messages)
        else:
            prompt = self._simple_prompt(messages)

        def _generate() -> str:
            outs = pipe(
                prompt,
                max_new_tokens=self.cfg.max_tokens,
                do_sample=self.cfg.temperature > 0.0,
                temperature=self.cfg.temperature,
                top_p=self.cfg.top_p,
                return_full_text=False,
            )
            if not outs:
                return ""
            # text-generation returns a list of dicts with "generated_text"
            text = outs[0].get("generated_text", "")
            return text

        text = await asyncio.to_thread(_generate)
        terms = _extract_terms_from_text(text, self.cfg.max_terms)
        _log.info("LLM expansion (local): generated %d terms", len(terms))
        return terms

    def _simple_prompt(self, messages: List[dict]) -> str:
        sys = ""
        usr = ""
        for m in messages:
            if m["role"] == "system":
                sys = m["content"]
            elif m["role"] == "user":
                usr = m["content"]
        return f"System: {sys}\nUser: {usr}\nAssistant:"
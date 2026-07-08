"""Bosch LLM helper.

Provides LLMRequest(prompt, ...) which calls Bosch's OpenAI-compatible
LLM endpoint. When running inside Bosch network, set proxy to
'http://username:password@rb-proxy-unix-de01.bosch.com:8080' (replace creds).
"""
from typing import Any, Dict, Iterator, Optional, Union
from io import BytesIO
import base64
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

from Common.config import load_config

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_SYSTEM_PROMPT_FILE = "bosch_system_prompt.txt"
REMOVE_LINE_PROMPT_FILES = ("prompt_removeline.txt", "prompt_RemoveLine.txt")


def _is_truthy_flag(raw_value: Any) -> bool:
    if isinstance(raw_value, bool):
        return raw_value
    if raw_value is None:
        return False
    return str(raw_value).strip().lower() in {"1", "true", "yes", "on", "y"}


def _is_stream_debug_enabled() -> bool:
    cfg = load_config()
    cfg_flag = cfg.get("BOSCH_LLM_STREAM_DEBUG")
    env_flag = os.getenv("BOSCH_LLM_STREAM_DEBUG")
    return _is_truthy_flag(cfg_flag) or _is_truthy_flag(env_flag)


def _preview_stream_obj(obj: Any, max_len: int = 500) -> str:
    if obj is None:
        return "None"

    try:
        if hasattr(obj, "model_dump"):
            payload = obj.model_dump(exclude_none=True)
        elif isinstance(obj, dict):
            payload = obj
        else:
            payload = {
                "type": getattr(obj, "type", None),
                "text": getattr(obj, "text", None),
                "content": getattr(obj, "content", None),
                "reasoning": getattr(obj, "reasoning", None),
                "reasoning_content": getattr(obj, "reasoning_content", None),
                "thought": getattr(obj, "thought", None),
                "finish_reason": getattr(obj, "finish_reason", None),
            }
        text = json.dumps(payload, ensure_ascii=False, default=str)
    except Exception:
        text = repr(obj)

    if len(text) > max_len:
        return f"{text[:max_len]}...<truncated {len(text) - max_len} chars>"
    return text


def _stream_debug_log(message: str) -> None:
    if not _is_stream_debug_enabled():
        return
    sys.stderr.write(f"[BoschLLM stream debug] {message}\n")
    sys.stderr.flush()


def _resolve_system_prompt_path() -> Path:
    """Resolve configured system prompt filename to an absolute path."""
    cfg = load_config()
    raw_filename = cfg.get("BOSCH_SYSTEM_PROMPT_FILE") or DEFAULT_SYSTEM_PROMPT_FILE
    filename = str(raw_filename).strip() or DEFAULT_SYSTEM_PROMPT_FILE

    candidate = Path(filename)
    if candidate.is_absolute():
        return candidate
    return PROMPTS_DIR / candidate


def _load_system_prompt() -> str:
    """Load multimodal system prompt from file for easier maintenance."""
    system_prompt_path = _resolve_system_prompt_path()
    try:
        return system_prompt_path.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise RuntimeError(f"Failed to read system prompt file: {system_prompt_path}") from e


system_prompt = _load_system_prompt()


def _load_remove_line_prompt() -> str:
    """Load fixed prompt text for image line-removal requests."""
    last_error: Optional[Exception] = None
    for filename in REMOVE_LINE_PROMPT_FILES:
        prompt_path = PROMPTS_DIR / filename
        try:
            prompt_text = prompt_path.read_text(encoding="utf-8").strip()
        except OSError as e:
            last_error = e
            continue

        if prompt_text:
            return prompt_text
        raise RuntimeError(f"Remove-line prompt file is empty: {prompt_path}")

    joined_files = ", ".join(REMOVE_LINE_PROMPT_FILES)
    raise RuntimeError(
        f"Failed to read remove-line prompt file. Checked: {joined_files}; last_error={last_error}"
    )


def _normalize_base_url(raw_url: Optional[str]) -> str:
    """Normalize Bosch endpoint to OpenAI-compatible base_url."""
    default_url = "https://aigc.bosch.com.cn/llmservice/api/v1"
    if not raw_url:
        return default_url

    url = raw_url.strip().rstrip("/")
    # Some configs store a full endpoint like .../chat/messages.
    # OpenAI client requires the API base root (ending with /api/v1).
    if url.endswith("/chat/messages"):
        return url[: -len("/chat/messages")]
    return url


def _normalize_proxy_url(raw_proxy: Optional[str]) -> Optional[str]:
    """Normalize proxy URL and percent-encode credentials.

    Accepts forms like:
    - http://username:password@host:8080
    - https://host:8443
    """
    if not raw_proxy:
        return None

    proxy = raw_proxy.strip()
    if not proxy:
        return None

    if "://" not in proxy:
        raise ValueError("Invalid proxy URL: missing scheme, e.g. http://host:8080")

    scheme, rest = proxy.split("://", 1)
    if "@" not in rest:
        return f"{scheme}://{rest}"

    # Use the last '@' to separate credentials from host part.
    # This still works if credential contains '@' and user has encoded it.
    userinfo, hostpart = rest.rsplit("@", 1)
    if ":" in userinfo:
        username, password = userinfo.split(":", 1)
    else:
        username, password = userinfo, ""

    encoded_username = quote(username, safe="")
    encoded_password = quote(password, safe="")
    encoded_userinfo = encoded_username
    if password != "":
        encoded_userinfo = f"{encoded_username}:{encoded_password}"

    return f"{scheme}://{encoded_userinfo}@{hostpart}"


def _build_openai_client(
    api_key_env: str,
    proxy: Optional[str],
):
    """Build OpenAI client with Bosch config and optional proxy."""
    try:
        from openai import OpenAI
        import httpx
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "No module named 'openai'. Please install dependency with: pip install openai"
        ) from e

    cfg = load_config()
    api_key = cfg.get(api_key_env) 
    api_url = _normalize_base_url(
        cfg.get("BOSCH_LLM_Url")
        or cfg.get("BOSCH_LLM_URL")
       
    )

    use_proxy_flag = _is_truthy_flag(cfg.get("BOSCH_PROXY"))
    configured_proxy = proxy or cfg.get("BOSCH_LLM_PROXY_URL")
    proxy_url = _normalize_proxy_url(configured_proxy)
    # Do not trust process env proxy variables because corporate NO_PROXY may
    # contain patterns (e.g. fe80::*) that break URL parsing in some clients.
    # BOSCH proxy is fully isolated and controlled only by BOSCH_PROXY in config.
    if use_proxy_flag and proxy_url:
        http_client = httpx.Client(proxy=proxy_url, trust_env=False)
    else:
        http_client = httpx.Client(trust_env=False)

    if not api_key:
        raise RuntimeError(f"API key not found in environment: {api_key_env}")

    client = OpenAI(
        api_key=api_key,
        base_url=api_url,
        http_client=http_client,
    )
    return client, api_url


def _get_bosch_request_timeout() -> float:
    """Return request timeout in seconds for Bosch LLM calls."""
    cfg = load_config()
    raw_timeout = (
        cfg.get("BOSCH_LLM_TIMEOUT")
        or cfg.get("BOSCH_LLM_TIMEOUT_SECONDS")

    )

    if raw_timeout in (None, ""):
        return 1200.0

    try:
        timeout = float(raw_timeout)
    except (TypeError, ValueError) as e:
        raise ValueError(
            "Invalid Bosch LLM timeout; use a positive number of seconds in "
            "BOSCH_LLM_TIMEOUT or BOSCH_LLM_TIMEOUT_SECONDS"
        ) from e

    if timeout <= 0:
        raise ValueError(
            "Invalid Bosch LLM timeout; value must be greater than 0"
        )

    return timeout


def _get_bosch_temperature() -> float:
    """Return temperature for Bosch LLM calls."""
    cfg = load_config()
    raw_temperature = (
        cfg.get("BOSCH_LLM_TEMPERATURE")
       
    )

    if raw_temperature in (None, ""):
        return 0.1

    try:
        temperature = float(raw_temperature)
    except (TypeError, ValueError) as e:
        raise ValueError(
            "Invalid Bosch LLM temperature; use a number in BOSCH_LLM_TEMPERATURE"
        ) from e

    if temperature < 0 or temperature > 2:
        raise ValueError(
            "Invalid Bosch LLM temperature; value must be between 0 and 2"
        )

    return temperature


def _get_bosch_max_tokens() -> Optional[int]:
    """Return max token budget for Bosch LLM calls, or None if unset."""
    cfg = load_config()
    raw_max_tokens = (
        cfg.get("BOSCH_LLM_MAX_TOKENS")
        or cfg.get("BOSCH_LLM_MAX_COMPLETION_TOKENS")
    )

    if raw_max_tokens in (None, ""):
        return None

    try:
        max_tokens = int(str(raw_max_tokens).strip())
    except (TypeError, ValueError) as e:
        raise ValueError(
            "Invalid BOSCH_LLM_MAX_TOKENS; use a positive integer"
        ) from e

    if max_tokens <= 0:
        raise ValueError("Invalid BOSCH_LLM_MAX_TOKENS; value must be greater than 0")

    return max_tokens


def _get_bosch_thinking_budget() -> Optional[float]:
    """Return thinking budget for reasoning-enabled requests, or None if unset."""
    cfg = load_config()
    raw_budget = cfg.get("BOSCH_LLM_THINKING_BUDGET")

    if raw_budget in (None, ""):
        return None

    try:
        budget = float(str(raw_budget).strip())
    except (TypeError, ValueError) as e:
        raise ValueError(
            "Invalid BOSCH_LLM_THINKING_BUDGET; use a non-negative number"
        ) from e

    if budget < 0:
        raise ValueError(
            "Invalid BOSCH_LLM_THINKING_BUDGET; value must be greater than or equal to 0"
        )

    return budget


def _normalize_model_list(raw_models: Any = None) -> list[str]:
    if raw_models is None:
        cfg = load_config()
        raw_models = cfg.get("BOSCH_LLM_ModelList")

    def _sort_models(items: list[str]) -> list[str]:
        return sorted(items, key=str.lower)

    if isinstance(raw_models, list):
        models = [str(item).strip() for item in raw_models if str(item).strip()]
        return _sort_models(models)

    if isinstance(raw_models, str):
        value = raw_models.strip()
        if not value:
            return []
        if value.startswith("["):
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list):
                    models = [str(item).strip() for item in parsed if str(item).strip()]
                    return _sort_models(models)
            except Exception:
                pass
        models = [item.strip() for item in value.split(",") if item.strip()]
        return _sort_models(models)

    return []


def _normalize_image_generation_size(size: str) -> str:
    """Normalize image size to Bosch generations format: width*height."""
    normalized_size = str(size or "").strip()
    if not normalized_size:
        raise ValueError("size must not be empty")

    if "x" in normalized_size.lower():
        width, separator, height = normalized_size.lower().partition("x")
        if width.isdigit() and separator and height.isdigit():
            return f"{width}*{height}"

    if "*" in normalized_size:
        width, separator, height = normalized_size.partition("*")
        if width.strip().isdigit() and separator and height.strip().isdigit():
            return f"{width.strip()}*{height.strip()}"

    raise ValueError("Invalid size format; expected widthxheight or width*height")


def _extract_delta_text(delta: Any) -> Optional[str]:
    """Extract text content from a stream delta object."""
    direct_text = getattr(delta, "text", None)
    if direct_text is None and isinstance(delta, dict):
        direct_text = delta.get("text")
    if isinstance(direct_text, str) and direct_text:
        return direct_text

    content = getattr(delta, "content", None)
    if content is None and isinstance(delta, dict):
        content = delta.get("content")
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                item_type = str(item.get("type") or "")
                if item_type in ("text", "output_text"):
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
            else:
                item_type = str(getattr(item, "type", "") or "")
                if item_type in ("text", "output_text"):
                    text = getattr(item, "text", None) or getattr(item, "content", None)
                    if text:
                        parts.append(str(text))
        if parts:
            return "".join(parts)

    refusal = getattr(delta, "refusal", None)
    if refusal is None and isinstance(delta, dict):
        refusal = delta.get("refusal")
    if isinstance(refusal, str) and refusal:
        return refusal

    return None


def _extract_delta_thought(delta: Any) -> Optional[str]:
    """Extract thought/reasoning content from a stream delta object."""
    reasoning = (
        getattr(delta, "reasoning_content", None)
        or getattr(delta, "reasoning", None)
        or getattr(delta, "thought", None)
    )
    if reasoning is None and isinstance(delta, dict):
        reasoning = (
            delta.get("reasoning_content")
            or delta.get("reasoning")
            or delta.get("thought")
        )

    if isinstance(reasoning, str):
        return reasoning

    if isinstance(reasoning, dict):
        text = reasoning.get("text") or reasoning.get("content")
        if text:
            return str(text)

    if isinstance(reasoning, list):
        parts: list[str] = []
        for item in reasoning:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(item, "text", None) or getattr(item, "content", None)
                if text:
                    parts.append(str(text))
        if parts:
            return "".join(parts)

    content = getattr(delta, "content", None)
    if content is None and isinstance(delta, dict):
        content = delta.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                item_type = str(item.get("type") or "")
                if item_type in ("reasoning", "thought"):
                    text = item.get("text") or item.get("content")
                    if text:
                        parts.append(str(text))
            else:
                item_type = str(getattr(item, "type", "") or "")
                if item_type in ("reasoning", "thought"):
                    text = getattr(item, "text", None) or getattr(item, "content", None)
                    if text:
                        parts.append(str(text))
        if parts:
            return "".join(parts)
    return None


def _extract_token_usage_from_chunk(chunk: Any, first_choice: Any) -> Dict[str, Optional[int]]:
    """Extract token usage from stream chunk when provider returns usage fields."""

    def _maybe_int(value: Any) -> Optional[int]:
        if value in (None, ""):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _pick_usage_value(usage_obj: Any, field_names: tuple[str, ...]) -> Optional[int]:
        if usage_obj is None:
            return None

        for field in field_names:
            if isinstance(usage_obj, dict):
                if field in usage_obj:
                    value = _maybe_int(usage_obj.get(field))
                    if value is not None:
                        return value
            else:
                if hasattr(usage_obj, field):
                    value = _maybe_int(getattr(usage_obj, field, None))
                    if value is not None:
                        return value
        return None

    usage = getattr(chunk, "usage", None)
    if usage is None and isinstance(chunk, dict):
        usage = chunk.get("usage")

    if usage is None:
        usage = getattr(first_choice, "usage", None)
        if usage is None and isinstance(first_choice, dict):
            usage = first_choice.get("usage")

    prompt_tokens = _pick_usage_value(usage, ("prompt_tokens", "input_tokens"))
    output_tokens = _pick_usage_value(usage, ("completion_tokens", "output_tokens"))
    total_tokens = _pick_usage_value(usage, ("total_tokens",))

    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def _iter_openai_stream_events(
    stream,
    include_thoughts: bool = False,
) -> Iterator[Dict[str, str]]:
    """Yield stream events using {'type': 'thought'|'text', 'text': ...}."""
    chunk_count = 0
    thought_count = 0
    text_count = 0
    last_finish_reason = None
    last_prompt_tokens = None
    last_output_tokens = None
    last_total_tokens = None
    for chunk_index, chunk in enumerate(stream, start=1):
        chunk_count = chunk_index
        choices = getattr(chunk, "choices", None)
        if choices is None and isinstance(chunk, dict):
            choices = chunk.get("choices")
        choices = choices or []
        if not choices:
            _stream_debug_log(f"chunk#{chunk_index} skipped: no choices")
            continue
        first_choice = choices[0]
        delta = getattr(first_choice, "delta", None)
        if delta is None and isinstance(first_choice, dict):
            delta = first_choice.get("delta")

        message = getattr(first_choice, "message", None)
        if message is None and isinstance(first_choice, dict):
            message = first_choice.get("message")

        finish_reason = getattr(first_choice, "finish_reason", None)
        if finish_reason is None and isinstance(first_choice, dict):
            finish_reason = first_choice.get("finish_reason")
        if finish_reason is not None:
            last_finish_reason = finish_reason

        usage_tokens = _extract_token_usage_from_chunk(chunk, first_choice)
        prompt_tokens = usage_tokens.get("prompt_tokens")
        output_tokens = usage_tokens.get("output_tokens")
        total_tokens = usage_tokens.get("total_tokens")
        if prompt_tokens is not None:
            last_prompt_tokens = prompt_tokens
        if output_tokens is not None:
            last_output_tokens = output_tokens
        if total_tokens is not None:
            last_total_tokens = total_tokens
        if (
            prompt_tokens is not None
            or output_tokens is not None
            or total_tokens is not None
        ):
            _stream_debug_log(
                "chunk#"
                f"{chunk_index} token usage: prompt={prompt_tokens}, output={output_tokens}, total={total_tokens}"
            )

        candidate_sources = []
        for candidate in (delta, message, first_choice):
            if candidate and all(candidate is not existing for existing in candidate_sources):
                candidate_sources.append(candidate)

        if not candidate_sources:
            _stream_debug_log(f"chunk#{chunk_index} skipped: no source")
            continue

        _stream_debug_log(
            f"chunk#{chunk_index} finish_reason={finish_reason}; "
            f"has_delta={bool(delta)}; has_message={bool(message)}; "
            f"source={_preview_stream_obj(candidate_sources[0])}"
        )

        if include_thoughts:
            thought = None
            for source in candidate_sources:
                thought = _extract_delta_thought(source)
                if thought:
                    break
            if thought:
                thought_count += 1
                _stream_debug_log(
                    f"chunk#{chunk_index} emit thought len={len(thought)}"
                )
                yield {"type": "thought", "text": thought}

        text = None
        for source in candidate_sources:
            text = _extract_delta_text(source)
            if text:
                break
        if text:
            text_count += 1
            _stream_debug_log(
                f"chunk#{chunk_index} emit text len={len(text)}"
            )
            yield {"type": "text", "text": text}
        else:
            _stream_debug_log(f"chunk#{chunk_index} no text extracted")

    _stream_debug_log(
        "stream end: "
        f"chunks={chunk_count}, thoughts={thought_count}, texts={text_count}, "
        f"last_finish_reason={last_finish_reason}, "
        f"token_usage(prompt={last_prompt_tokens}, output={last_output_tokens}, total={last_total_tokens})"
    )
    if include_thoughts and thought_count > 0 and text_count == 0:
        _stream_debug_log(
            "stream end with thoughts but no text; likely model stopped before final answer "
            "(e.g. token budget/finish_reason=length) or endpoint returned reasoning-only"
        )


def _iter_openai_stream_text(stream) -> Iterator[str]:
    """Yield text-only deltas from OpenAI chat completion stream."""
    for event in _iter_openai_stream_events(stream, include_thoughts=False):
        text = event.get("text")
        if text:
            yield text


def _to_sse_stream(text_iter: Iterator[str]) -> Iterator[str]:
    """Convert text chunks into SSE frames."""
    for text in text_iter:
        yield f"data: {json.dumps({'content': text}, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def _to_sse_event_stream(event_iter: Iterator[Dict[str, str]]) -> Iterator[str]:
    """Convert thought/text events into SSE frames."""
    for event in event_iter:
        event_type = str(event.get("type") or "text")
        text = str(event.get("text") or "")
        payload = json.dumps({"type": event_type, "text": text}, ensure_ascii=False)
        yield f"event: {event_type}\ndata: {payload}\n\n"
    yield "event: done\ndata: [DONE]\n\n"


def _create_completion_with_fallback(
    client,
    model: str,
    messages,
    include_thoughts: bool = True,
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
):
    timeout = _get_bosch_request_timeout()
    temperature = _get_bosch_temperature()
    max_tokens = _get_bosch_max_tokens()

    base_kwargs = {
        "model": model,
        "messages": messages,
        "timeout": timeout,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        base_kwargs["tools"] = tools
    if tool_choice is not None:
        base_kwargs["tool_choice"] = tool_choice

    def _create_with_token_fallback(**kwargs):
        token_markers = (
            "max_tokens",
            "max_completion_tokens",
            "unexpected keyword argument",
            "unknown parameter",
            "unsupported",
        )
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            if max_tokens is None:
                raise

            msg = str(e).lower()
            if "max_tokens" in kwargs and any(marker in msg for marker in token_markers):
                _stream_debug_log(
                    "max_tokens rejected by endpoint/sdk; retrying with max_completion_tokens"
                )
                retry_kwargs = dict(kwargs)
                retry_kwargs.pop("max_tokens", None)
                retry_kwargs["max_completion_tokens"] = max_tokens
                return client.chat.completions.create(**retry_kwargs)

            if "max_completion_tokens" in kwargs and any(marker in msg for marker in token_markers):
                _stream_debug_log(
                    "max_completion_tokens rejected by endpoint/sdk; retrying without token cap"
                )
                retry_kwargs = dict(kwargs)
                retry_kwargs.pop("max_completion_tokens", None)
                return client.chat.completions.create(**retry_kwargs)

            raise

    # Bosch endpoint only supports enable_thinking on stream calls.
    # This helper is for non-stream completion, so never attach thinking flags here.
    return _create_with_token_fallback(**base_kwargs)




def _create_stream_completion_with_fallback(
    client,
    model: str,
    messages,
    include_thoughts: bool = True,
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
):
    """Create stream completion and gracefully fallback if thinking flag is unsupported."""
    timeout = _get_bosch_request_timeout()
    temperature = _get_bosch_temperature()
    max_tokens = _get_bosch_max_tokens()
    thinking_budget = _get_bosch_thinking_budget()
    base_kwargs = {
        "model": model,
        "messages": messages,
        "stream": True,
        "timeout": timeout,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    if tools:
        base_kwargs["tools"] = tools
    if tool_choice is not None:
        base_kwargs["tool_choice"] = tool_choice

    def _create_with_token_fallback(**kwargs):
        token_markers = (
            "max_tokens",
            "max_completion_tokens",
            "unexpected keyword argument",
            "unknown parameter",
            "unsupported",
        )
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            if max_tokens is None:
                raise

            msg = str(e).lower()
           

            if "max_tokens" in kwargs and any(marker in msg for marker in token_markers):
                _stream_debug_log(
                    "max_tokens rejected by endpoint/sdk; retrying with max_completion_tokens"
                )
                retry_kwargs = dict(kwargs)
                retry_kwargs.pop("max_tokens", None)
                retry_kwargs["max_completion_tokens"] = max_tokens
                return client.chat.completions.create(**retry_kwargs)

            if "max_completion_tokens" in kwargs and any(marker in msg for marker in token_markers):
                _stream_debug_log(
                    "max_completion_tokens rejected by endpoint/sdk; retrying without token cap"
                )
                retry_kwargs = dict(kwargs)
                retry_kwargs.pop("max_completion_tokens", None)
                return client.chat.completions.create(**retry_kwargs)

            raise

    if not include_thoughts:
        return _create_with_token_fallback(**base_kwargs)

    extra_body = {"enable_thinking": True}
    if thinking_budget is not None:
        extra_body["thinking_budget"] = thinking_budget

    # Prefer extra_body passthrough for broad SDK compatibility.
    try:
        return _create_with_token_fallback(
            **base_kwargs,
            extra_body=extra_body,
        )
    except Exception as e:
        msg = str(e).lower()
        unsupported_markers = (
            "enable_thinking",
            "extra_body",
            "unexpected keyword argument",
            "unknown parameter",
            "unsupported",
        )
        if any(marker in msg for marker in unsupported_markers):
            return _create_with_token_fallback(**base_kwargs)
        raise


def LLMRequest(
    prompt: str,
    model: str = "qwenPlus",
    api_key_env: str = "BOSCH_APP_KEY",
    proxy: Optional[str] = None,
    stream: bool = True,
    sse: bool = True,
    include_thoughts: bool = True,
) -> Union[str, Iterator[str], Iterator[Dict[str, str]]]:
    """Send `prompt` to Bosch LLM and return the assistant reply string.

    Args:
        prompt: user prompt to send.
        model: model name (default: "qwenPlus").
        api_key_env: environment variable name that holds the API key.
        proxy: optional proxy URL like
            'http://username:password@rb-proxy-unix-de01.bosch.com:8080'.
        stream: if True, return an iterator that yields text chunks.
        sse: if True, return SSE-formatted chunks (requires stream=True).
        include_thoughts: if True and stream=True, include thought events.

    Returns:
        The assistant response text.
    """
    if sse and not stream:
        raise ValueError("sse=True requires stream=True")

    client, api_url = _build_openai_client(api_key_env=api_key_env, proxy=proxy)

    if stream:
        try:
            stream_completion = _create_stream_completion_with_fallback(
                client=client,
                model=model,
                messages=[{"role": "user", "content": prompt}],
                include_thoughts=include_thoughts,
            )
        except Exception as e:
            raise RuntimeError(
                f"Bosch LLM stream request failed: {e}; base_url={api_url}; model={model}"
            ) from e

        if include_thoughts:
            event_iter = _iter_openai_stream_events(
                stream_completion,
                include_thoughts=True,
            )
            if sse:
                return _to_sse_event_stream(event_iter)
            return event_iter

        text_iter = _iter_openai_stream_text(stream_completion)
        if sse:
            return _to_sse_stream(text_iter)
        return text_iter

    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as e:
        raise RuntimeError(
            f"Bosch LLM request failed: {e}; base_url={api_url}; model={model}"
        ) from e

    # return the assistant message text
    return completion.choices[0].message.content


def LLMMultimodalRequest(
    text_prompt: str,
    image_urls: Union[str, list[str]],
    model: str = "qwen3.5-plua",
    api_key_env: str = "BOSCH_APP_KEY",
    proxy: Optional[str] = None,
    stream: bool = True,
    sse: bool = False,
    include_thoughts: bool = True,
) -> Union[str, Iterator[str], Iterator[Dict[str, str]]]:
    """Send text + image URL to Bosch multimodal LLM and return reply text.

    Args:
        text_prompt: text prompt to send.
        image_urls: one or multiple image URLs accessible by the model endpoint.
        model: multimodal model name (default: "qwen3-omni-flash").
        api_key_env: environment variable name that holds the API key.
        proxy: optional proxy URL like
            'http://username:password@rb-proxy-unix-de01.bosch.com:8080'.
        stream: if True, return an iterator that yields text chunks.
        sse: if True, return SSE-formatted chunks (requires stream=True).
        include_thoughts: if True and stream=True, include thought events.

    Returns:
        The assistant response text.
    """
    if sse and not stream:
        raise ValueError("sse=True requires stream=True")

    client, api_url = _build_openai_client(api_key_env=api_key_env, proxy=proxy)

    if isinstance(image_urls, str):
        normalized_image_urls = [image_urls]
    else:
        normalized_image_urls = [url for url in image_urls if isinstance(url, str) and url]

    if not normalized_image_urls:
        raise ValueError("image_urls must include at least one non-empty image URL")

    user_content = [
        {
            "type": "text",
            "text": text_prompt,
        }
    ]
    for image_url in normalized_image_urls:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_url},
            }
        )

    messages = [
        # {
        #     "role": "system", 
        #     "content": system_prompt
        #  },
        {
            "role": "user",
            "content": user_content,
        }
    ]
    prepared_messages = messages

    if not stream:
        try:
            fallback_completion = _create_completion_with_fallback(
                client=client,
                model=model,
                messages=prepared_messages,
                include_thoughts=include_thoughts,
                tools=None,
                tool_choice=None,
            )
        except Exception as e:
            raise RuntimeError(
                f"Bosch multimodal LLM fallback request failed: {e}; base_url={api_url}; model={model}"
            ) from e
        return fallback_completion.choices[0].message.content or ""

    try:
        final_stream = _create_stream_completion_with_fallback(
            client=client,
            model=model,
            messages=prepared_messages,
            include_thoughts=include_thoughts,
        )
    except Exception as e:
        raise RuntimeError(
            f"Bosch multimodal LLM final stream failed: {e}; base_url={api_url}; model={model}"
        ) from e

    if include_thoughts:
        event_iter = _iter_openai_stream_events(
            final_stream,
            include_thoughts=True,
        )
        if sse:
            return _to_sse_event_stream(event_iter)
        return event_iter

    text_iter = _iter_openai_stream_text(final_stream)
    if sse:
        return _to_sse_stream(text_iter)
    return text_iter



def BoschImageEditRequest(
    image_bytes: bytes,
    filename: str = "image.png",
    mime_type: str = "image/png",
    model: str = "Qwen-Image-Edit",
    api_key_env: str = "BOSCH_APP_KEY",
) -> Dict[str, Any]:
    """Call Bosch remove-line image generation and return Dify-compatible payload."""
    if not image_bytes:
        raise ValueError("image_bytes must not be empty")

    try:
        import httpx
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "No module named 'httpx'. Please install dependency with: pip install httpx"
        ) from e

    cfg = load_config()
    api_key = cfg.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"API key not found in environment: {api_key_env}")

    base_url = _normalize_base_url(
        cfg.get("BOSCH_LLM_Url")
        or cfg.get("BOSCH_LLM_URL")
    )
    endpoint_url = f"{base_url.rstrip('/')}/images/generations"

    use_proxy_flag = _is_truthy_flag(cfg.get("BOSCH_PROXY"))
    configured_proxy = cfg.get("BOSCH_LLM_PROXY_URL")
    proxy_url = _normalize_proxy_url(configured_proxy)
    timeout = _get_bosch_request_timeout()
    prompt = _load_remove_line_prompt()

    image_data_url = f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"
    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_data_url],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    client_kwargs: Dict[str, Any] = {
        "timeout": timeout,
        "trust_env": False,
    }
    if use_proxy_flag and proxy_url:
        client_kwargs["proxy"] = proxy_url

    try:
        with httpx.Client(**client_kwargs) as http_client:
            response = http_client.post(
                endpoint_url,
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            response_payload = response.json()
    except httpx.HTTPStatusError as e:
        response_text = e.response.text.strip()
        raise RuntimeError(
            "Bosch image edit request failed: "
            f"status={e.response.status_code}; base_url={base_url}; model={model}; "
            f"endpoint={endpoint_url}; response={response_text}"
        ) from e
    except Exception as e:
        raise RuntimeError(
            f"Bosch image edit request failed: {e}; base_url={base_url}; model={model}; endpoint={endpoint_url}"
        ) from e

    data = response_payload.get("data") or []
    if not data:
        raise RuntimeError("Bosch image edit returned no image data")

    first_item = data[0]
    if not isinstance(first_item, dict):
        raise RuntimeError("Bosch image edit returned invalid image data")

    image_url = first_item.get("url")
    b64_json_value = first_item.get("b64_json")
    generated_image_bytes: Optional[bytes] = None

    # Bosch images/generations often returns URL only; download to provide binary result as base64.
    if image_url and not b64_json_value:
        try:
            with httpx.Client(**client_kwargs) as download_client:
                image_response = download_client.get(str(image_url))
                image_response.raise_for_status()
                generated_image_bytes = image_response.content
                b64_json_value = base64.b64encode(generated_image_bytes).decode("ascii")
        except Exception as e:
            raise RuntimeError(
                f"Bosch image download failed: {e}; image_url={image_url}"
            ) from e

    if generated_image_bytes is None and b64_json_value:
        try:
            generated_image_bytes = base64.b64decode(b64_json_value)
        except Exception as e:
            raise RuntimeError("Bosch image returned invalid base64 payload") from e

    if not generated_image_bytes:
        raise RuntimeError("Bosch image edit returned no downloadable image payload")

    try:
        import cv2
        import numpy as np

        from Business.PDFSplitService import pdf_split_service
    except ModuleNotFoundError as e:
        raise RuntimeError(f"Required image processing dependency is missing: {e}") from e

    image_array = cv2.imdecode(np.frombuffer(generated_image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image_array is None:
        raise RuntimeError("Bosch image download could not be decoded as an image")

    file_url = image_url
    if not file_url and b64_json_value:
        file_url = f"data:{mime_type};base64,{b64_json_value}"

    file_item: Dict[str, Any] = {
        "type": "image",
        "transfer_method": "remote_url" if image_url else "local_file",
        "url": file_url,
        "mime_type": mime_type,
        "filename": filename or "image.png",
    }

    crop_img, bbox = pdf_split_service._projection_cut_image(image_array)
    if crop_img is not None and bbox is not None:
        crop_bytes = pdf_split_service.encode_png_bytes(crop_img)
        file_item["crop_bbox"] = bbox
        file_item["crop_image"] = "data:image/png;base64," + base64.b64encode(crop_bytes).decode("ascii")
    else:
        file_item["crop_error"] = "未检测到有效内容区域"

    return {
        "files": [file_item],
        "Message": str(response_payload.get("msg") or first_item.get("revised_prompt") or "Operation Success"),
    }



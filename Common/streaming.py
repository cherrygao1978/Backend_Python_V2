import json
from typing import Any, Dict, Iterable, Iterator, Union


def to_sse_stream(chunks: Iterable[Union[str, Dict[str, Any], None]]) -> Iterator[str]:
    """Convert text/event chunks to SSE frames with thought delta handling."""
    last_text = ""
    last_thought = ""
    try:
        for chunk in chunks:
            if chunk is None:
                continue

            if isinstance(chunk, dict):
                event_type = str(chunk.get("type") or "message")
                text = str(chunk.get("text") or "")
            else:
                event_type = "text"
                text = str(chunk).rstrip("\n")

            if event_type == "text":
                if text.startswith(last_text):
                    if text == last_text:
                        continue
                    last_text = text
                else:
                    last_text = f"{last_text}{text}" if last_text else text
                    text = last_text

            if event_type == "thought":
                if text.startswith(last_thought):
                    if text == last_thought:
                        continue
                    delta = text[len(last_thought):]
                    last_thought = text
                    text = delta
                else:
                    if last_thought and not text.startswith(last_thought):
                        last_thought = text
                    else:
                        last_thought = f"{last_thought}{text}" if last_thought else text

            payload = json.dumps({"type": event_type, "text": text}, ensure_ascii=False)

            # Emit named SSE events for both thought and text.
            if event_type == "message":
                event_type = "text"
            yield f"event: {event_type}\ndata: {payload}\n\n"
    except Exception as e:
        payload = json.dumps(
            {"type": "error", "text": f"SSE stream internal error: {e}"},
            ensure_ascii=False,
        )
        yield f"event: error\ndata: {payload}\n\n"
    finally:
        # Emit a single done event marker expected by the frontend parser.
        yield "event: done\ndata: [DONE]\n\n"

"""Adapt the planner's and Agent's chat messages to native API protocols."""
from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit


def llm_api_style(value: Any, endpoint: str = "") -> str:
    style = str(value or "").strip().lower().replace("-", "_")
    if style in {"messages", "chat", "chat_completions"}:
        return "messages"
    if style in {"responses", "anthropic"}:
        return style
    if style:
        raise ValueError(f"Unsupported LLM API style: {style}")
    path = urlsplit(endpoint).path.rstrip("/")
    if path.endswith("/messages"):
        return "anthropic"
    return "responses" if path.endswith("/responses") else "messages"


def llm_request(
    payload: dict[str, Any], *, api_key: str, anthropic: bool,
) -> tuple[dict[str, Any], dict[str, str]]:
    if not anthropic:
        return payload, {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

    messages: list[dict[str, Any]] = []
    system: list[dict[str, Any]] = []
    for message in payload["messages"]:
        role = message["role"]
        if role in {"system", "developer"}:
            system.extend(_content_blocks(message.get("content")))
            continue
        if role == "tool":
            blocks = [{
                "type": "tool_result",
                "tool_use_id": message["tool_call_id"],
                "content": _content_blocks(message.get("content")),
            }]
            role = "user"
        else:
            blocks = _content_blocks(message.get("content"))
            for call in message.get("tool_calls") or []:
                function = call["function"]
                arguments = function.get("arguments") or "{}"
                blocks.append({
                    "type": "tool_use", "id": call["id"], "name": function["name"],
                    "input": json.loads(arguments) if isinstance(arguments, str) else arguments,
                })
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": blocks})

    request: dict[str, Any] = {
        "model": payload["model"],
        "messages": messages,
        "max_tokens": payload.get("max_tokens") or payload.get("max_completion_tokens") or 1024,
    }
    if system:
        request["system"] = system
    # Recent Claude models reject the older sampling controls.
    if payload.get("tools"):
        request["tools"] = [{
            "name": tool["function"]["name"],
            "description": tool["function"].get("description", ""),
            "input_schema": tool["function"]["parameters"],
        } for tool in payload["tools"]]
        choice = payload.get("tool_choice") or "auto"
        request["tool_choice"] = {"type": "any" if choice == "required" else choice}
    return request, {
        "Content-Type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }


def _content_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks = []
    for part in content or []:
        if part["type"] == "text":
            blocks.append(part)
        elif part["type"] == "image_url":
            url = part["image_url"]["url"]
            if url.startswith("data:"):
                mime, encoded = url.removeprefix("data:").split(";base64,", 1)
                source = {"type": "base64", "media_type": mime, "data": encoded}
            else:
                source = {"type": "url", "url": url}
            blocks.append({"type": "image", "source": source})
        else:
            raise ValueError(f"Unsupported LLM message block: {part['type']}")
    return blocks


def llm_response(data: dict[str, Any], *, anthropic: bool) -> dict[str, Any]:
    if not anthropic:
        return data
    blocks = data.get("content") or []
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "\n".join(block["text"] for block in blocks if block["type"] == "text"),
    }
    tool_calls = [{
        "type": "function", "id": block["id"],
        "function": {
            "name": block["name"],
            "arguments": json.dumps(block["input"], ensure_ascii=False),
        },
    } for block in blocks if block["type"] == "tool_use"]
    if tool_calls:
        message["tool_calls"] = tool_calls
    stop = data.get("stop_reason")
    finish = {
        "end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls",
        "max_tokens": "length", "refusal": "content_filter",
    }.get(stop, stop)
    usage = data.get("usage") or {}
    cached = usage.get("cache_read_input_tokens", 0)
    input_tokens = usage.get("input_tokens", 0) + cached + usage.get("cache_creation_input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    return {
        "id": data.get("id"),
        "model": data.get("model"),
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": input_tokens, "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
    }

"""Read public answer text and complete tool calls from compatible SSE APIs.

Only output text is sent to the UI. Reasoning, tool arguments and raw events
remain internal. A tool call is never returned before a terminal model event.
"""
from __future__ import annotations

import contextlib
import http.client
import json
import time
from typing import Any, Callable, Iterator


class AgentStreamInterrupted(RuntimeError):
    """A transport interruption before any tool calls could be executed."""


def _events(response: Any, *, deadline: float,
            is_cancelled: Callable[[], bool] | None) -> Iterator[dict[str, Any]]:
    iterator = iter(response)
    sock = getattr(getattr(getattr(response, 'fp', None), 'raw', None), '_sock', None)
    data: list[str] = []
    received = 0
    while True:
        if is_cancelled and is_cancelled():
            raise RuntimeError('agent turn cancelled')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('agent stream exceeded request deadline')
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.settimeout(max(0.1, remaining))
        try:
            raw = next(iterator)
        except StopIteration:
            if data:
                value = json.loads('\n'.join(data))
                if isinstance(value, dict):
                    yield value
            return
        except (http.client.IncompleteRead, http.client.RemoteDisconnected, ConnectionError) as error:
            raise AgentStreamInterrupted('agent stream connection was interrupted') from error
        received += len(raw)
        if received > 16 * 1024 * 1024:
            raise ValueError('agent stream exceeded response size limit')
        line = raw.decode('utf-8').rstrip('\r\n')
        if line.startswith('data:'):
            value = line[5:].lstrip(' ')
            if value == '[DONE]':
                return
            if value:
                data.append(value)
        elif not line and data:
            value = json.loads('\n'.join(data))
            data = []
            if isinstance(value, dict):
                yield value


def read_agent_stream(
    response: Any,
    *,
    responses_api: bool,
    on_text: Callable[[str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    timeout_seconds: float = 120,
) -> dict[str, Any]:
    items: dict[int, dict[str, Any]] = {}
    text_parts: dict[int, list[str]] = {}
    chat_text: list[str] = []
    chat_tools: dict[int, dict[str, Any]] = {}
    chat_finish = None
    result: dict[str, Any] = {}
    for event in _events(response, deadline=time.monotonic() + timeout_seconds,
                         is_cancelled=is_cancelled):
        if isinstance(event.get('usage'), dict):
            result['usage'] = event['usage']
        if event.get('id'):
            result['id'] = event['id']
        if event.get('error') or event.get('type') in {'error', 'response.failed'}:
            detail = event.get('error') or (event.get('response') or {}).get('error') or event
            message = detail.get('message') if isinstance(detail, dict) else str(detail)
            raise RuntimeError('agent streaming request failed: ' + str(message or 'provider error')[:500])
        if responses_api:
            kind = event.get('type')
            index = int(event.get('output_index') or 0)
            if kind in {'response.output_item.added', 'response.output_item.done'}:
                item = event.get('item')
                if isinstance(item, dict):
                    items[index] = {**items.get(index, {}), **item}
            elif kind == 'response.function_call_arguments.delta':
                item = items.setdefault(index, {'type': 'function_call'})
                item['arguments'] = str(item.get('arguments') or '') + str(event.get('delta') or '')
            elif kind == 'response.function_call_arguments.done':
                items.setdefault(index, {'type': 'function_call'})['arguments'] = str(event.get('arguments') or '')
            elif kind == 'response.output_text.delta' and isinstance(event.get('delta'), str):
                delta = event['delta']
                text_parts.setdefault(index, []).append(delta)
                if on_text and delta:
                    on_text(delta)
            elif kind in {'response.completed', 'response.incomplete', 'response.cancelled'}:
                terminal = event.get('response')
                if not isinstance(terminal, dict):
                    raise ValueError('agent stream terminal response is missing')
                result.update(terminal)
                if not result.get('output'):
                    for item_index, parts in text_parts.items():
                        if not items.get(item_index, {}).get('content'):
                            items[item_index] = {**items.get(item_index, {}), 'type': 'message', 'role': 'assistant',
                                'content': [{'type': 'output_text', 'text': ''.join(parts)}]}
                    result['output'] = [items[key] for key in sorted(items)]
                result['status'] = result.get('status') or kind.removeprefix('response.')
                return result
            continue
        for choice in event.get('choices') or []:
            if choice.get('index', 0) != 0:
                continue
            delta = choice.get('delta') or {}
            text = delta.get('content')
            if isinstance(text, str):
                chat_text.append(text)
                if on_text and text:
                    on_text(text)
            for piece in delta.get('tool_calls') or []:
                tool = chat_tools.setdefault(int(piece.get('index') or 0), {
                    'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}})
                if piece.get('id'):
                    tool['id'] = piece['id']
                function = piece.get('function') or {}
                for key in ('name', 'arguments'):
                    tool['function'][key] += str(function.get(key) or '')
            if choice.get('finish_reason') is not None:
                chat_finish = choice['finish_reason']
    if not responses_api and chat_finish is not None:
        message: dict[str, Any] = {'role': 'assistant', 'content': ''.join(chat_text)}
        if chat_tools:
            message['tool_calls'] = [chat_tools[key] for key in sorted(chat_tools)]
        return {**result, 'choices': [{'index': 0, 'message': message, 'finish_reason': chat_finish}]}
    raise AgentStreamInterrupted('agent stream ended before a terminal response; no tool calls were executed')

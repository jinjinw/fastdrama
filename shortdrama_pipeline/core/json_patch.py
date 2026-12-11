"""Minimal JSON Pointer patch operations used by the plan editor."""

from __future__ import annotations

import json
from typing import Any


def apply_json_patch(data: Any, operations: list[Any]) -> Any:
    """Apply the supported ``set``, ``append`` and ``remove`` operations."""

    target = json.loads(json.dumps(data, ensure_ascii=False, default=str))
    for raw in operations:
        if not isinstance(raw, dict):
            raise ValueError("patch operations must be objects")
        op = str(raw.get("op") or "set").strip().lower()
        path = str(raw.get("path") or "").strip()
        if not path.startswith("/"):
            raise ValueError(f"patch path must be a JSON Pointer starting with /: {path}")
        parent, key = pointer_parent(target, path, create=op in {"set", "append"})
        if op == "set":
            pointer_set(parent, key, raw.get("value"))
        elif op == "append":
            current = pointer_get(parent, key)
            if not isinstance(current, list):
                raise ValueError(f"append target must be a list: {path}")
            current.append(raw.get("value"))
        elif op == "remove":
            pointer_remove(parent, key)
        else:
            raise ValueError(f"unsupported patch op: {op}")
    return target


def pointer_parent(target: Any, path: str, *, create: bool) -> tuple[Any, str]:
    parts = [pointer_unescape(part) for part in path.split("/")[1:]]
    if not parts:
        raise ValueError("patch path must not point at document root")
    current = target
    for part in parts[:-1]:
        if isinstance(current, list):
            current = current[pointer_index(part, len(current), allow_append=False)]
        elif isinstance(current, dict):
            if part not in current:
                if not create:
                    raise KeyError(f"missing JSON Pointer segment: {part}")
                current[part] = {}
            current = current[part]
        else:
            raise ValueError(
                f"cannot traverse JSON Pointer through non-container: {part}"
            )
    return current, parts[-1]


def pointer_get(parent: Any, key: str) -> Any:
    if isinstance(parent, list):
        return parent[pointer_index(key, len(parent), allow_append=False)]
    if isinstance(parent, dict):
        if key not in parent:
            raise KeyError(f"missing JSON Pointer key: {key}")
        return parent[key]
    raise ValueError("JSON Pointer parent must be object or array")


def pointer_set(parent: Any, key: str, value: Any) -> None:
    if isinstance(parent, list):
        if key == "-":
            parent.append(value)
            return
        index = pointer_index(key, len(parent), allow_append=True)
        if index == len(parent):
            parent.append(value)
        else:
            parent[index] = value
        return
    if isinstance(parent, dict):
        parent[key] = value
        return
    raise ValueError("JSON Pointer parent must be object or array")


def pointer_remove(parent: Any, key: str) -> None:
    if isinstance(parent, list):
        del parent[pointer_index(key, len(parent), allow_append=False)]
        return
    if isinstance(parent, dict):
        if key not in parent:
            raise KeyError(f"missing JSON Pointer key: {key}")
        del parent[key]
        return
    raise ValueError("JSON Pointer parent must be object or array")


def pointer_index(value: str, length: int, *, allow_append: bool) -> int:
    if value == "-" and allow_append:
        return length
    try:
        index = int(value)
    except ValueError as error:
        raise ValueError(
            f"array JSON Pointer segment must be an integer: {value}"
        ) from error
    upper = length if allow_append else length - 1
    if index < 0 or index > upper:
        raise IndexError(f"array index out of range: {index}")
    return index


def pointer_unescape(value: str) -> str:
    return value.replace("~1", "/").replace("~0", "~")

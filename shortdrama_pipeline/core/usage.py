from __future__ import annotations

import time
import threading
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import read_json, write_json

_USAGE_LOCK = threading.RLock()


def api_usage_from_response(
    response: dict[str, Any],
    *,
    stage: str,
    provider: str,
    model: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    entry = {
        "stage": stage,
        "provider": provider,
        "model": model,
        "created_at": time.time(),
        "usage": usage,
        **_normalized_token_usage(usage),
    }
    metrics = response.get("_shortdrama_request_metrics")
    if isinstance(metrics, dict):
        for key in (
            "latency_ms",
            "attempts",
            "retry_count",
            "timeout_seconds",
            "endpoint",
            "last_error_type",
            "last_status",
        ):
            if metrics.get(key) is not None:
                entry[key] = metrics.get(key)
    clean_metadata = {
        key: value
        for key, value in (metadata or {}).items()
        if key in {"kind", "id", "name", "shot_id", "shot_title", "line_index"}
    }
    if clean_metadata:
        entry["metadata"] = clean_metadata
    return entry


def provider_last_api_usage(provider: Any) -> dict[str, Any] | None:
    usage = getattr(provider, "last_api_usage", None)
    return usage if isinstance(usage, dict) else None


def provider_api_usage_calls(provider: Any) -> list[dict[str, Any]]:
    calls = getattr(provider, "last_api_usage_calls", None)
    if isinstance(calls, list):
        return [call for call in calls if isinstance(call, dict)]
    usage = provider_last_api_usage(provider)
    return [usage] if usage else []


def usage_calls_from_asset_results(results: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    if isinstance(results, dict):
        iterable = results.values()
    elif isinstance(results, list):
        iterable = results
    else:
        iterable = [results]
    for result in iterable:
        metadata = getattr(result, "metadata", None)
        if isinstance(metadata, dict):
            usage = metadata.get("api_usage")
            if isinstance(usage, dict):
                calls.append(usage)
    return calls


def extract_api_usage_calls(value: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    if isinstance(value, dict):
        usage = value.get("api_usage")
        if isinstance(usage, dict) and isinstance(usage.get("usage"), dict):
            calls.append(usage)
        for key, child in value.items():
            if key == "api_usage":
                continue
            calls.extend(extract_api_usage_calls(child))
    elif isinstance(value, list):
        for child in value:
            calls.extend(extract_api_usage_calls(child))
    return calls


def build_api_usage_report(
    calls: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    priced_calls: list[dict[str, Any]] = []
    for call in calls:
        clean_call = _clean_call(call)
        cost = _estimate_call_cost(clean_call, config or {})
        if cost is not None:
            clean_call["estimated_cost_usd"] = cost
        priced_calls.append(clean_call)

    totals = _empty_totals()
    by_stage: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    pricing_missing_models: set[str] = set()
    priced_count = 0

    for call in priced_calls:
        _add_call_to_totals(totals, call)
        stage = str(call.get("stage") or "unknown")
        model = str(call.get("model") or "unknown")
        _add_call_to_totals(by_stage.setdefault(stage, _empty_totals()), call)
        _add_call_to_totals(by_model.setdefault(model, _empty_totals()), call)
        if call.get("estimated_cost_usd") is None:
            pricing_missing_models.add(model)
        else:
            priced_count += 1

    report = {
        "calls": priced_calls,
        "summary": {
            **totals,
            "call_count": len(priced_calls),
            "priced_call_count": priced_count,
            "unpriced_call_count": len(priced_calls) - priced_count,
            "pricing_missing_models": sorted(pricing_missing_models),
            "by_stage": by_stage,
            "by_model": by_model,
        },
    }
    return report


def public_usage_summary(report: dict[str, Any]) -> dict[str, Any]:
    summary = report.get("summary")
    return summary if isinstance(summary, dict) else {}


def write_run_usage(
    run_dir: Path,
    calls: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    report = build_api_usage_report(calls, config)
    write_json(run_dir / "usage.json", report)
    return report


def append_run_usage_calls(
    run_dir: Path,
    calls: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with _USAGE_LOCK:
        existing: list[dict[str, Any]] = []
        usage_path = run_dir / "usage.json"
        if usage_path.exists():
            try:
                data = read_json(usage_path)
                raw_calls = data.get("calls")
                if isinstance(raw_calls, list):
                    existing = [call for call in raw_calls if isinstance(call, dict)]
            except Exception:
                existing = []
        report = write_run_usage(run_dir, existing + calls, config)
        manifest_path = run_dir / "manifest.json"
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            manifest["api_usage"] = public_usage_summary(report)
            manifest["api_usage_path"] = str(usage_path)
            write_json(manifest_path, manifest)
        return report


def read_run_usage_calls(run_dir: Path) -> list[dict[str, Any]]:
    usage_path = run_dir / "usage.json"
    if not usage_path.exists():
        return []
    try:
        data = read_json(usage_path)
    except Exception:
        return []
    raw_calls = data.get("calls")
    if not isinstance(raw_calls, list):
        return []
    return [call for call in raw_calls if isinstance(call, dict)]


def _normalized_token_usage(usage: dict[str, Any]) -> dict[str, Any]:
    prompt_details = _dict_value(usage, "prompt_tokens_details", "input_tokens_details")
    completion_details = _dict_value(
        usage,
        "completion_tokens_details",
        "output_tokens_details",
    )
    input_tokens = _int_value(usage, "input_tokens", "prompt_tokens")
    output_tokens = _int_value(usage, "output_tokens", "completion_tokens")
    total_tokens = _int_value(usage, "total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens or 0,
        "output_tokens": output_tokens or 0,
        "total_tokens": total_tokens or 0,
        "reasoning_tokens": _int_value(
            usage,
            "reasoning_tokens",
            nested=(completion_details, "reasoning_tokens"),
        )
        or 0,
        "image_tokens": _int_value(
            usage,
            "image_tokens",
            nested=(completion_details, "image_tokens"),
        )
        or 0,
        "text_output_tokens": _int_value(
            usage,
            "text_tokens",
            nested=(completion_details, "text_tokens"),
        )
        or 0,
        "cached_tokens": _int_value(
            usage,
            "cached_tokens",
            nested=(prompt_details, "cached_tokens"),
        )
        or 0,
    }


def _estimate_call_cost(call: dict[str, Any], config: dict[str, Any]) -> float | None:
    model = str(call.get("model") or "")
    price = _pricing_for_model(model, config)
    if not price:
        return None
    if "total_per_1m_usd" in price:
        return round(float(call.get("total_tokens") or 0) * float(price["total_per_1m_usd"]) / 1_000_000, 8)
    input_price = _first_price(
        price,
        "input_per_1m_usd",
        "prompt_per_1m_usd",
        "input_text_image_per_1m_usd",
    )
    cached_input_price = _first_price(
        price,
        "cached_input_per_1m_usd",
        "cached_prompt_per_1m_usd",
    )
    output_price = _first_price(
        price,
        "output_per_1m_usd",
        "completion_per_1m_usd",
        "text_and_thinking_output_per_1m_usd",
    )
    image_output_price = _first_price(price, "image_output_per_1m_usd")
    if input_price is None and cached_input_price is None and output_price is None and image_output_price is None:
        return None
    input_tokens = int(call.get("input_tokens") or 0)
    cached_tokens = min(int(call.get("cached_tokens") or 0), input_tokens)
    uncached_input_tokens = max(input_tokens - cached_tokens, 0)
    output_tokens = int(call.get("output_tokens") or 0)
    image_tokens = min(int(call.get("image_tokens") or 0), output_tokens)
    text_and_reasoning_output_tokens = max(output_tokens - image_tokens, 0)

    input_cost = uncached_input_tokens * float(input_price or 0) / 1_000_000
    cached_cost = cached_tokens * float(cached_input_price if cached_input_price is not None else input_price or 0) / 1_000_000
    output_cost = text_and_reasoning_output_tokens * float(output_price or 0) / 1_000_000
    image_cost = image_tokens * float(image_output_price if image_output_price is not None else output_price or 0) / 1_000_000
    return round(input_cost + cached_cost + output_cost + image_cost, 8)


def _first_price(price: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = price.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _pricing_for_model(model: str, config: dict[str, Any]) -> dict[str, Any] | None:
    usage_config = config.get("usage", {})
    pricing = {}
    if isinstance(usage_config, dict) and isinstance(usage_config.get("pricing"), dict):
        pricing.update(usage_config["pricing"])
    if isinstance(config.get("usage_pricing"), dict):
        pricing.update(config["usage_pricing"])
    if not pricing:
        return None
    if isinstance(pricing.get(model), dict):
        return pricing[model]
    lower_model = model.lower()
    for key, value in pricing.items():
        if str(key).lower() == lower_model and isinstance(value, dict):
            return value
    return None


def _clean_call(call: dict[str, Any]) -> dict[str, Any]:
    clean = dict(call)
    clean.pop("estimated_cost_usd", None)
    clean.update(_normalized_token_usage(clean.get("usage", {}) if isinstance(clean.get("usage"), dict) else {}))
    clean["stage"] = str(clean.get("stage") or "unknown")
    clean["provider"] = str(clean.get("provider") or "unknown")
    clean["model"] = str(clean.get("model") or "unknown")
    for key in ("latency_ms", "attempts", "retry_count", "timeout_seconds", "last_status"):
        if key in clean:
            try:
                clean[key] = int(clean.get(key) or 0)
            except (TypeError, ValueError):
                clean.pop(key, None)
    if "endpoint" in clean:
        clean["endpoint"] = str(clean.get("endpoint") or "")
    if "last_error_type" in clean:
        clean["last_error_type"] = str(clean.get("last_error_type") or "")
    return clean


def _empty_totals() -> dict[str, Any]:
    return {
        "call_count": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "image_tokens": 0,
        "text_output_tokens": 0,
        "cached_tokens": 0,
        "estimated_cost_usd": None,
    }


def _add_call_to_totals(totals: dict[str, Any], call: dict[str, Any]) -> None:
    totals["call_count"] = int(totals.get("call_count") or 0) + 1
    for key in (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "reasoning_tokens",
        "image_tokens",
        "text_output_tokens",
        "cached_tokens",
    ):
        totals[key] = int(totals.get(key) or 0) + int(call.get(key) or 0)
    cost = call.get("estimated_cost_usd")
    if cost is not None:
        current = float(totals.get("estimated_cost_usd") or 0)
        totals["estimated_cost_usd"] = round(current + float(cost), 8)


def _dict_value(data: dict[str, Any], *keys: str) -> dict[str, Any]:
    for key in keys:
        value = data.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _int_value(
    data: dict[str, Any],
    *keys: str,
    nested: tuple[dict[str, Any], str] | None = None,
) -> int | None:
    for key in keys:
        value = data.get(key)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    if nested is not None:
        nested_data, nested_key = nested
        value = nested_data.get(nested_key)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    return None

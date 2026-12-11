"""Model-authored drawing instructions, separate from immutable story facts.

Python validates and transports these strings. It must not expand them into a
second drawing brief or classify their meaning with story keywords.
"""
from __future__ import annotations

from typing import Any

from shortdrama_pipeline.core.prompt_text import normalize_prompt_punctuation


IMAGE_PROMPT_MAX_CHARS = 600

IMAGE_PROMPT_RULE = (
    '先说画什么，再写必要的状态、构图、画风与保留项。'
    '不抄JSON字段、不混用语种、不写检查清单、不堆叠同义禁令。'
    '用最少必要文字说清，不为凑字数扩写。'
    '需要显露的既定字样写全原文、不扩写；只描述可见内容，隐藏标记不补到可见面。'
    '人物和物件用名称，不编图片序号；真实附图关系由传图层提供。'
    '多人同框时各用一项明显外观特征绑定名称与位置，不复述全套人设。'
)


def image_prompt_schema(purpose: str, *, limit: int = 500, english: bool = False) -> dict[str, Any]:
    language = '英语' if english else '中文'
    length_hint = f'目标不超过{limit * 4 // 5}字符（含空格）。' if english else ''
    return {'type': 'string', 'minLength': 1, 'maxLength': limit,
            'description': f'写完整、自然的{language}绘图指令。{length_hint}' + IMAGE_PROMPT_RULE + purpose}


def checked_image_prompt(value: Any, *, limit: int = IMAGE_PROMPT_MAX_CHARS) -> str:
    """Reject missing/overlong output instead of truncating a requirement."""
    if not isinstance(value, str) or not 0 < len(value.strip()) <= limit:
        raise ValueError(f'image_prompt must contain 1–{limit} characters')
    return normalize_prompt_punctuation(value.strip())


def asset_image_prompt(asset: Any) -> str:
    value = getattr(asset, 'image_prompt', '')
    return checked_image_prompt(value) if value else ''

"""Transient, public turn progress; no per-token filesystem writes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentTurnProgress:
    message_id: str
    started_at: float
    parts: dict[int, str] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    label: str = '正在理解你的需求'

    def update(self, event: dict[str, Any]) -> None:
        kind = event.get('type')
        if kind == 'phase':
            self.label = {
                'thinking': '正在整理下一步',
                'research': '正在查阅资料',
                'working': '正在执行操作',
                'research_ready': '已查到资料，正在核对与整理',
                'retrying': '连接暂时中断，正在重试',
            }.get(str(event.get('phase')), self.label)
        elif kind == 'assistant_text':
            # A request retry replaces its own draft, never appends it twice.
            self.parts[int(event.get('part') or 0)] = str(event.get('text') or '')
            if event.get('text'):
                self.label = '正在撰写回复'
        elif kind == 'research_note':
            key, content = str(event.get('id') or ''), str(event.get('content') or '').strip()
            if key and content:
                self.notes[key] = content[:10000]
                # This is a display bound, not a bound on agent/tool execution.
                if len(self.notes) > 8:
                    self.notes.pop(next(iter(self.notes)))

    def preview(self) -> dict[str, Any]:
        return {
            'id': self.message_id,
            'role': 'assistant',
            'content': '\n\n'.join(text.strip() for _, text in sorted(self.parts.items()) if text.strip()),
            'created_at': self.started_at,
            'pending': True,
            'progress_label': self.label,
            'research_notes': [{'content': content} for content in self.notes.values()],
        }

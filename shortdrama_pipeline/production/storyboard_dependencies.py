"""Distinguish mandatory continuity from a preferred layout reference."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable


class StoryboardPrerequisites:
    """Release optional edges on failure, never mandatory continuity edges.

    A failed layout exemplar is not a failed character/scene/prop input. The
    image builder can use the canonical inputs without that optional exemplar.
    """

    def __init__(
        self,
        indices: Iterable[int],
        *,
        hard: dict[int, set[int]],
        preferred: dict[int, set[int]],
    ) -> None:
        self.indices = set(indices)
        self.hard = {index: set(values) & self.indices for index, values in hard.items()}
        self.preferred = {index: set(values) & self.indices for index, values in preferred.items()}
        self.pending = {
            index: self.hard.get(index, set()) | self.preferred.get(index, set())
            for index in self.indices
        }
        self.children: dict[int, set[int]] = defaultdict(set)
        for index, values in self.pending.items():
            if index in values:
                raise ValueError('A storyboard cannot depend on itself')
            for value in values:
                self.children[value].add(index)
        self.released: set[int] = set()
        self.resolved: dict[int, bool] = {}

    def refresh(self, index: int, *, hard: set[int], preferred: set[int]) -> bool:
        """Publish this task's predecessors once its planning fields arrive."""
        hard, preferred = hard & self.indices, preferred & self.indices
        parents = hard | preferred
        if index in parents:
            raise ValueError('A storyboard cannot depend on itself')
        for parent in self.hard.get(index, set()) | self.preferred.get(index, set()):
            self.children[parent].discard(index)
        self.hard[index], self.preferred[index] = hard, preferred
        self.pending[index] = {parent for parent in parents
                               if parent not in self.resolved
                               or (parent in hard and not self.resolved[parent])}
        for parent in parents:
            self.children[parent].add(index)
        if self.pending[index]:
            self.released.discard(index)
            return False
        self.released.add(index)
        return True

    def initial_ready(self) -> list[int]:
        ready = sorted(index for index, values in self.pending.items() if not values)
        self.released.update(ready)
        return ready

    def has_preferred_children(self, index: int) -> bool:
        return any(
            index in self.preferred.get(child, set()) and index not in self.hard.get(child, set())
            for child in self.children.get(index, ())
        )

    def resolve(self, index: int, *, succeeded: bool) -> list[int]:
        """A late success cannot release an already submitted child twice."""
        self.resolved[index] = succeeded
        ready = []
        for child in sorted(self.children.get(index, ())):
            if succeeded or index not in self.hard.get(child, set()):
                self.pending[child].discard(index)
            if not self.pending[child] and child not in self.released:
                self.released.add(child)
                ready.append(child)
        return ready

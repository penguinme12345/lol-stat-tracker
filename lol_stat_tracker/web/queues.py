"""Game mode filters: named groups of Riot queue IDs that the site can filter stats, trends and coaching by."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

# Order is the order the site shows them in. "all" means no filter.
QUEUE_GROUPS: dict[str, tuple[str, frozenset[int]]] = {
    "ranked": ("Ranked (Solo + Flex)", frozenset({420, 440})),
    "solo": ("Ranked Solo/Duo", frozenset({420})),
    "flex": ("Ranked Flex", frozenset({440})),
    "draft": ("Normal Draft", frozenset({400})),
    "blind": ("Normal Blind", frozenset({430})),
    "quickplay": ("Swiftplay / Quickplay", frozenset({480, 490})),
}
ALL = "all"


class UnknownQueueGroup(ValueError):
    pass


def normalize(group: str | None) -> str:
    key = (group or ALL).strip().lower()
    if key != ALL and key not in QUEUE_GROUPS:
        raise UnknownQueueGroup(f"Unknown game mode. Use one of: {', '.join([ALL, *QUEUE_GROUPS])}.")
    return key


def queue_ids(group: str | None) -> frozenset[int] | None:
    """Queue IDs in a group, or None for no filter."""
    key = normalize(group)
    return None if key == ALL else QUEUE_GROUPS[key][1]


def available(queue_id_counts: Iterable[int] | Counter) -> list[dict[str, Any]]:
    """The groups a player has games in, with game counts. "ranked" only shows when it adds something over solo."""
    counts = queue_id_counts if isinstance(queue_id_counts, Counter) else Counter(queue_id_counts)
    total = sum(counts.values())
    out = [{"key": ALL, "label": "All modes", "games": total}]
    for key, (label, ids) in QUEUE_GROUPS.items():
        games = sum(counts.get(q, 0) for q in ids)
        if not games:
            continue
        if key == "ranked":
            # Only worth offering when the player has both ranked queues.
            if not (counts.get(420) and counts.get(440)):
                continue
        out.append({"key": key, "label": label, "games": games})
    return out

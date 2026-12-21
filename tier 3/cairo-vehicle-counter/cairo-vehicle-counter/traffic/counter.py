"""Virtual line-crossing counter with per-class and per-direction tallies."""

from __future__ import annotations

from collections import Counter

Point = tuple[float, float]


def side_of_line(point: Point, start: Point, end: Point) -> float:
    """Signed cross product: its sign says which side of the line a point is on."""
    return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (
        point[0] - start[0]
    )


class LineCounter:
    """Count each track at most once when its path crosses a line segment."""

    def __init__(self, start: Point, end: Point) -> None:
        if start == end:
            raise ValueError("Counting line needs two different points")
        self.start, self.end = start, end
        self._last: dict[int, Point] = {}  # last position that was off the line
        self.counted: set[int] = set()
        self.totals: Counter[str] = Counter()
        self.by_direction: dict[str, Counter[str]] = {
            "forward": Counter(),
            "backward": Counter(),
        }

    def check(self, track_id: int, position: Point) -> str | None:
        """Record a position; return the direction if the track has just crossed.

        For a left-to-right horizontal line, "forward" means moving down the image.
        """
        side = side_of_line(position, self.start, self.end)
        if side == 0:
            return None
        previous = self._last.get(track_id)
        self._last[track_id] = position
        if previous is None or track_id in self.counted:
            return None
        previous_side = side_of_line(previous, self.start, self.end)
        if previous_side * side > 0:
            return None
        # The movement must cross the segment itself, not its infinite extension.
        if side_of_line(self.start, previous, position) * side_of_line(
            self.end, previous, position
        ) > 0:
            return None
        self.counted.add(track_id)
        return "forward" if side > 0 else "backward"

    def add(self, label: str, direction: str) -> None:
        """Tally one counted vehicle."""
        self.totals[label] += 1
        self.by_direction[direction][label] += 1

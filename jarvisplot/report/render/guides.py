"""Design-mode overlays.

The operations returned here are painted outside the report-content markers.
They use the body plan and do not rebuild it.
"""

from __future__ import annotations

from typing import Any

from ..ops import AlphaOp, RectOp
from ..page_env import PageEnv
from ..page_layout import PageBook


def design_operations(book: PageBook, env: PageEnv, placed: tuple[Any, ...], *, grid: bool = True, rulers: bool = True) -> tuple[Any, ...]:
    operations: list[Any] = []
    if not grid:
        rulers_only(book, env, operations) if rulers else None
        return tuple(operations)
    grid_node = book.roots["page_grid"]
    if grid_node.content.visible:
        if env.full_frame:
            regions = ((0.0, 0.0, env.frame.content_w, env.content_h),)
        else:
            regions = tuple(
                (block.x, block.y, block.w, block.measured.content_h)
                for block in placed
                if block.type == "figure"
            )
        operations.extend(grid_node.compose(env, regions).operations)
        operations.append(AlphaOp(grid_node.card.style.wash, (
            RectOp(0.0, 0.0, env.frame.content_w, env.content_h, fill="#FFFFFF"),
        )))
    if rulers:
        rulers_only(book, env, operations)
    return tuple(operations)


def rulers_only(book: PageBook, env: PageEnv, operations: list[Any]) -> None:
    column = book.roots["column_ruler"]
    if column.content.visible:
        operations.extend(column.compose(env).operations)
    if env.full_frame:
        row = book.roots["row_ruler"]
        if row.content.visible:
            operations.extend(row.compose(env).operations)


def annotation_operations(book: PageBook, env: PageEnv, placed: tuple[Any, ...]) -> tuple[Any, ...]:
    ruler = book.roots["height_ruler"]
    if not ruler.content.visible:
        return ()
    return ruler.compose(env, placed).operations


def furniture_operations(book: PageBook, env: PageEnv) -> tuple[tuple[Any, ...], tuple[tuple[str, float, float, float, float], ...]]:
    operations: list[Any] = []
    boxes: list[tuple[str, float, float, float, float]] = []
    header = book.roots["page_header"]
    footer = book.roots["page_footer"]
    if header.content.visible:
        drawn = header.compose(env)
        operations.extend(drawn.operations)
        boxes.extend(drawn.boxes)
    if footer.content.visible:
        operations.extend(footer.compose(env).operations)
    return tuple(operations), tuple(boxes)

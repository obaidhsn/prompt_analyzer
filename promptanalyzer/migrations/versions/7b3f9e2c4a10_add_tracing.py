"""add tracing columns (trace/span tree for agents)

Revision ID: 7b3f9e2c4a10
Revises: 1adc6ae96adc
Create Date: 2026-12-22 10:00:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from alembic import op

revision: str = "7b3f9e2c4a10"
down_revision: str | None = "1adc6ae96adc"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMNS: tuple[tuple[str, sa.types.TypeEngine[Any]], ...] = (
    ("trace_id", sa.String(length=64)),
    ("span_id", sa.String(length=64)),
    ("parent_span_id", sa.String(length=64)),
    ("kind", sa.String(length=32)),
    ("span_name", sa.String(length=255)),
    ("started_at", sa.DateTime()),
)


def upgrade() -> None:
    bind = op.get_bind()
    existing = {c["name"] for c in sa.inspect(bind).get_columns("runs")}
    with op.batch_alter_table("runs", schema=None) as batch_op:
        for name, type_ in _COLUMNS:
            if name not in existing:  # may already exist via runtime auto-upgrade
                batch_op.add_column(sa.Column[Any](name, type_, nullable=True))
    indexes = {i["name"] for i in sa.inspect(bind).get_indexes("runs")}
    with op.batch_alter_table("runs", schema=None) as batch_op:
        if "ix_runs_trace" not in indexes:
            batch_op.create_index("ix_runs_trace", ["trace_id"], unique=False)
        if "ix_runs_parent_span" not in indexes:
            batch_op.create_index("ix_runs_parent_span", ["parent_span_id"], unique=False)
        if "ix_runs_span_id" not in indexes:
            batch_op.create_index("ix_runs_span_id", ["span_id"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("runs", schema=None) as batch_op:
        batch_op.drop_index("ix_runs_span_id")
        batch_op.drop_index("ix_runs_parent_span")
        batch_op.drop_index("ix_runs_trace")
        for name, _ in reversed(_COLUMNS):
            batch_op.drop_column(name)

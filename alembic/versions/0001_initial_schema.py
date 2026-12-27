"""Initial schema for manufacturing copilot MySQL tables.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-27
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "machines",
        sa.Column("machine_id", sa.String(32), primary_key=True),
        sa.Column("line_id", sa.String(32), nullable=False),
        sa.Column("machine_type", sa.String(48), nullable=False),
        sa.Column("model_name", sa.String(64), nullable=False),
        sa.Column("thresholds", sa.JSON(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
    )
    op.create_index("ix_machines_line_id", "machines", ["line_id"])
    op.create_index("ix_machines_machine_type", "machines", ["machine_type"])

    op.create_table(
        "telemetry_events",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("machine_id", sa.String(32), nullable=False),
        sa.Column("machine_type", sa.String(48), nullable=False),
        sa.Column("sensor", sa.String(48), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("unit", sa.String(16), nullable=False),
        sa.Column("error_code", sa.String(32), nullable=True),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
    )
    op.create_index("ix_telemetry_machine_ts", "telemetry_events", ["machine_id", "ts"])
    op.create_index("ix_telemetry_type_sensor", "telemetry_events", ["machine_type", "sensor"])

    op.create_table(
        "correlated_incidents",
        sa.Column("incident_id", sa.String(48), primary_key=True),
        sa.Column("machine_id", sa.String(32), nullable=False),
        sa.Column("machine_type", sa.String(48), nullable=False),
        sa.Column("fault_code", sa.String(64), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("trigger_sensors", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("detected_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_incidents_machine_detected", "correlated_incidents", ["machine_id", "detected_at"]
    )
    op.create_index(
        "ix_incidents_fault_status", "correlated_incidents", ["fault_code", "status"]
    )

    op.create_table(
        "action_candidates",
        sa.Column("candidate_id", sa.String(32), primary_key=True),
        sa.Column("title", sa.String(160), nullable=False),
        sa.Column("category", sa.String(32), nullable=False),
        sa.Column("machine_type", sa.String(48), nullable=False),
        sa.Column("fault_code", sa.String(64), nullable=False),
        sa.Column("urgency", sa.Float(), nullable=False),
        sa.Column("fix_rate", sa.Float(), nullable=False),
        sa.Column("mttr_min", sa.Integer(), nullable=False),
        sa.Column("stock", sa.Integer(), nullable=False),
        sa.Column("cost", sa.Float(), nullable=False),
        sa.Column("part_number", sa.String(48), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
    )
    op.create_index("ix_candidates_mt_fc", "action_candidates", ["machine_type", "fault_code"])
    op.create_index("ix_candidates_fc", "action_candidates", ["fault_code"])

    op.create_table(
        "sop_documents",
        sa.Column("sop_id", sa.String(32), primary_key=True),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("machine_type", sa.String(48), nullable=False),
        sa.Column("fault_code", sa.String(64), nullable=False),
        sa.Column("version", sa.String(16), nullable=False),
        sa.Column("safety_level", sa.String(24), nullable=False),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
    )
    op.create_index("ix_sop_documents_machine_type", "sop_documents", ["machine_type"])
    op.create_index("ix_sop_documents_fault_code", "sop_documents", ["fault_code"])

    op.create_table(
        "sop_chunks",
        sa.Column("chunk_id", sa.String(48), primary_key=True),
        sa.Column(
            "sop_id",
            sa.String(32),
            sa.ForeignKey("sop_documents.sop_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("machine_type", sa.String(48), nullable=False),
        sa.Column("fault_code", sa.String(64), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("keywords", sa.JSON(), nullable=False),
    )
    op.create_index("ix_sop_chunks_sop_id", "sop_chunks", ["sop_id"])
    op.create_index("ix_sop_chunks_mt_fc", "sop_chunks", ["machine_type", "fault_code"])


def downgrade() -> None:
    op.drop_table("sop_chunks")
    op.drop_table("sop_documents")
    op.drop_table("action_candidates")
    op.drop_table("correlated_incidents")
    op.drop_table("telemetry_events")
    op.drop_table("machines")

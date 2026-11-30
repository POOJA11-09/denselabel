"""annotation provenance: original AI proposal, model version, corrections, rejection reason

Revision ID: 0002
Revises: 0001
"""
from alembic import op
import sqlalchemy as sa

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # only ADDS nullable / defaulted columns: existing annotations stay valid (provenance = unknown)
    with op.batch_alter_table("annotations") as b:
        b.add_column(sa.Column("original_segmentation", sa.JSON(), nullable=True))
        b.add_column(sa.Column("original_label_id", sa.Integer(), nullable=True))
        b.add_column(sa.Column("model_version_id", sa.Integer(), nullable=True))
        b.add_column(sa.Column("corrections", sa.Integer(), nullable=False, server_default="0"))
        b.add_column(sa.Column("rejected_reason", sa.String(length=30), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("annotations") as b:
        for c in ("rejected_reason", "corrections", "model_version_id", "original_label_id", "original_segmentation"):
            b.drop_column(c)

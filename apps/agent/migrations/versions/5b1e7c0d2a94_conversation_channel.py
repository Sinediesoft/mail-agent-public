"""conversation channel

Revision ID: 5b1e7c0d2a94
Revises: 913df8a0c796
Create Date: 2026-12-12 09:00:00

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '5b1e7c0d2a94'
down_revision: Union[str, Sequence[str], None] = '913df8a0c796'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('conversations', sa.Column('channel', sa.String(length=16), server_default='web', nullable=False))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('conversations', 'channel')

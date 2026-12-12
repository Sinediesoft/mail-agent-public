"""memory_replaces：memory_items 加「取代」欄位（P6-2，決策 #81）

Revision ID: a173b0e6b067
Revises: 8732465ff200
Create Date: 2026-12-07 15:32:28.979798

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a173b0e6b067'
down_revision: Union[str, Sequence[str], None] = '8732465ff200'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('memory_items', sa.Column('replaces_id', sa.BigInteger(), nullable=True))
    op.create_foreign_key('memory_items_replaces_id_fkey', 'memory_items', 'memory_items',
                          ['replaces_id'], ['id'], ondelete='SET NULL')


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint('memory_items_replaces_id_fkey', 'memory_items', type_='foreignkey')
    op.drop_column('memory_items', 'replaces_id')

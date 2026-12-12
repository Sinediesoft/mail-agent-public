"""memory_uses：每次注入了哪筆記憶（P6-3，決策 #86）

Revision ID: 7edbd8bc5de8
Revises: a173b0e6b067
Create Date: 2026-12-07 16:16:33.067569

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '7edbd8bc5de8'
down_revision: Union[str, Sequence[str], None] = 'a173b0e6b067'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('memory_uses',
    sa.Column('id', sa.BigInteger(), sa.Identity(always=False), nullable=False),
    sa.Column('conversation_id', sa.String(length=32), nullable=False),
    sa.Column('run_id', sa.String(length=32), nullable=False),
    sa.Column('step', sa.Integer(), nullable=False),
    sa.Column('call_id', sa.String(length=200), nullable=True),
    sa.Column('memory_id', sa.BigInteger(), nullable=False),
    sa.Column('reason', sa.String(length=16), nullable=False),
    sa.Column('similarity', sa.Float(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['conversation_id'], ['conversations.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_memory_uses_conversation_id'), 'memory_uses', ['conversation_id'], unique=False)
    op.create_index(op.f('ix_memory_uses_memory_id'), 'memory_uses', ['memory_id'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_memory_uses_memory_id'), table_name='memory_uses')
    op.drop_index(op.f('ix_memory_uses_conversation_id'), table_name='memory_uses')
    op.drop_table('memory_uses')

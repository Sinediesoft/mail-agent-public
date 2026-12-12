"""情節記憶（P6-5，決策 #92–#98）：一段對話一筆情節、寫到哪則訊息、讀過外部內容沒；注入紀錄可以指向情節

Revision ID: 730fa39f442b
Revises: beb0861f9786
Create Date: 2026-12-08 13:26:34.736643

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '730fa39f442b'
down_revision: Union[str, Sequence[str], None] = 'beb0861f9786'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # episodes 在 P6-1 建好後一直是空的，新增 NOT NULL 欄位不用預設值
    op.add_column('episodes', sa.Column('last_message_id', sa.BigInteger(), nullable=False))
    op.add_column('episodes', sa.Column('tainted', sa.Boolean(), server_default='false', nullable=False))
    op.add_column('episodes', sa.Column('provider', sa.String(length=32), nullable=False))
    op.add_column('episodes', sa.Column('model', sa.String(length=128), nullable=False))
    op.add_column('episodes', sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False))
    op.create_index('episodes_entities', 'episodes', ['entities'], unique=False, postgresql_using='gin')
    op.create_unique_constraint('episodes_conversation_id_key', 'episodes', ['conversation_id'])
    op.add_column('memory_uses', sa.Column('episode_id', sa.BigInteger(), nullable=True))
    op.alter_column('memory_uses', 'memory_id', existing_type=sa.BIGINT(), nullable=True)
    op.create_index(op.f('ix_memory_uses_episode_id'), 'memory_uses', ['episode_id'], unique=False)
    op.create_check_constraint('memory_uses_one_target', 'memory_uses', '(memory_id IS NULL) <> (episode_id IS NULL)')


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint('memory_uses_one_target', 'memory_uses', type_='check')
    op.drop_index(op.f('ix_memory_uses_episode_id'), table_name='memory_uses')
    op.execute('DELETE FROM memory_uses WHERE memory_id IS NULL')
    op.alter_column('memory_uses', 'memory_id', existing_type=sa.BIGINT(), nullable=False)
    op.drop_column('memory_uses', 'episode_id')
    op.drop_constraint('episodes_conversation_id_key', 'episodes', type_='unique')
    op.drop_index('episodes_entities', table_name='episodes', postgresql_using='gin')
    op.drop_column('episodes', 'updated_at')
    op.drop_column('episodes', 'model')
    op.drop_column('episodes', 'provider')
    op.drop_column('episodes', 'tainted')
    op.drop_column('episodes', 'last_message_id')

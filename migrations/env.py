import os
import sys
from logging.config import fileConfig

from sqlalchemy import create_engine, pool

from alembic import context

# --- PHẦN SỬA ĐỔI 1: Thêm đường dẫn để Python tìm thấy thư mục 'app' ---
sys.path.append(os.getcwd())

# --- PHẦN SỬA ĐỔI 2: Import Base từ file gom Model của bạn ---
from app.db.base import Base #
from app.core.config import settings

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config
_migration_url = (getattr(settings, "DIRECT_URL", "") or "").strip() or settings.DATABASE_URL
config.set_main_option("sqlalchemy.url", _migration_url.replace("%", "%%"))

# Interpret the config file for Python logging.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# --- PHẦN SỬA ĐỔI 3: Gán MetaData để hỗ trợ autogenerate ---
target_metadata = Base.metadata #

# (Giữ nguyên các phần còn lại bên dưới của bạn)
def run_migrations_offline() -> None:
    url = _migration_url
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()

def run_migrations_online() -> None:
    connectable = create_engine(
        _migration_url,
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection, target_metadata=target_metadata
        )

        with context.begin_transaction():
            context.run_migrations()

if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
import os

from sqlalchemy import create_engine


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg:///aegis"
)


def get_engine():
    """Create a SQLAlchemy database engine."""

    return create_engine(
        DATABASE_URL,
        pool_pre_ping=True
    )
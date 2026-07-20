from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from backend.app.config import settings

# SQLite database engine creation
engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in settings.DATABASE_URL else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def get_db():
    """Dependency for providing database session to API routes or background agents."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_database():
    """Create all tables in the database if they do not exist."""
    Base.metadata.create_all(bind=engine)

# test_db.py
from src.metadata.db_manager import DatabaseManager
from config import settings

if __name__ == "__main__":
    db = DatabaseManager()
    session = db.get_session()
    print("Successfully connected to PostgreSQL database!")
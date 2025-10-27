from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, scoped_session
from sqlalchemy.pool import QueuePool
from .models import Base, VideoStream, VideoMetadata
from datetime import datetime
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, db_url=None):
        self.db_url = db_url or settings.DB_URL
        if not self.db_url:
            raise ValueError("Database URL not configured. Set SURVEILX_DB_URL in .env")
            
        logger.info(f"Connecting to database: {self._mask_password(self.db_url)}")
        
        self.engine = create_engine(
            self.db_url,
            poolclass=QueuePool,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,  # Enable connection health checks
            pool_recycle=3600,   # Recycle connections after 1 hour
        )
        
        self.Session = scoped_session(sessionmaker(bind=self.engine))
        self._create_tables()
        
    def _mask_password(self, db_url: str) -> str:
        """Mask password in database URL for logging"""
        if "@" in db_url:
            parts = db_url.split("@", 1)
            return f"{parts[0].split('//')[0]}//***:***@{parts[1]}"
        return db_url
        
    def _create_tables(self):
        """Create all tables if they don't exist"""
        try:
            Base.metadata.create_all(self.engine)
            logger.info("Database tables created/verified")
        except Exception as e:
            logger.error(f"Error creating database tables: {e}")
            raise

    def get_session(self):
        """Get a new database session"""
        return self.Session()

    def insert_video_stream(self, camera_id, status: str = "captured"):
        session = self.get_session()
        try:
            vs = VideoStream(
                camera_id=camera_id,
                status=status,
            )
            session.add(vs)
            session.commit()
            session.refresh(vs)
            return vs
        finally:
            session.close()

    def insert_video_metadata(self, timestamp,
                              frame_id,
                              camera_location=None,
                              resolution=None,
                              violence_label=None,
                              violence_score=None,
                              detections=None,
                              embedding=None,
                              embedding_model=None,
                              metadata_json=None,
                              video_stream_id=None):
        session = self.get_session()
        try:
            vm = VideoMetadata(
                video_stream_id=video_stream_id,
                frame_id=frame_id,
                timestamp=timestamp,
                camera_location=camera_location,
                resolution=resolution,
                violence_label=violence_label,
                violence_score=violence_score,
                detections=detections or {},
                embedding=embedding,
                embedding_model=embedding_model,
                metadata_json=metadata_json or {},
            )
            session.add(vm)
            session.commit()
            session.refresh(vm)
            return vm
        finally:
            session.close()

    def query_metadata(self, **filters):
        session = self.get_session()
        try:
            q = session.query(VideoMetadata)
            for k, v in filters.items():
                if hasattr(VideoMetadata, k):
                    q = q.filter(getattr(VideoMetadata, k) == v)
            return q.all()
        finally:
            session.close()

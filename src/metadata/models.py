# module1/src/metadata/models.py
from sqlalchemy import (
    Column, Integer, String, TIMESTAMP, ForeignKey, JSON, Float
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship

Base = declarative_base()

class VideoStream(Base):
    __tablename__ = "video_streams"

    id = Column(Integer, primary_key=True, autoincrement=True)
    camera_id = Column(String(50), nullable=False)
    created_at = Column(TIMESTAMP, server_default=func.now())
    status = Column(String(20), default="captured")

    metadata_entries = relationship("VideoMetadata", back_populates="video_stream")

class VideoMetadata(Base):
    __tablename__ = "video_metadata"

    id = Column(Integer, primary_key=True, autoincrement=True)
    video_stream_id = Column(Integer, ForeignKey("video_streams.id"), nullable=True)
    frame_id = Column(String(200), unique=True, index=True, nullable=False)
    timestamp = Column(TIMESTAMP, nullable=False)
    camera_location = Column(String(100))
    resolution = Column(String(20))
    # future-friendly fields for detection & vector search
    violence_label = Column(String(50))           # e.g., shooting, burglary, fighting, stealing
    violence_score = Column(Float)                # model confidence
    detections = Column(JSON, default={})         # arbitrary detection payloads
    embedding = Column(JSON, default=None)        # store vector as list[float] (future pgvector)
    embedding_model = Column(String(100))         # which model produced the embedding
    metadata_json = Column(JSON, default={})

    video_stream = relationship("VideoStream", back_populates="metadata_entries")

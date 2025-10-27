# module1/src/video_capture/camera_manager.py
import threading
from yt_dlp import YoutubeDL

class CameraManager:
    """Manages discovery and connection of YouTube-based camera streams."""

    def __init__(self, camera_sources: dict):
        self.camera_sources = camera_sources
        self.connections = {}
        self.locks = {cam_id: threading.Lock() for cam_id in camera_sources}

    def discover_cameras(self):
        """List all available cameras."""
        return list(self.camera_sources.keys())

    def _resolve_youtube_url(self, youtube_url):
        """Return a direct video stream URL for OpenCV."""
        ydl_opts = {"quiet": True, "format": "best[ext=mp4]/best"}
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=False)
            return info["url"]

    def connect_camera(self, camera_id):
        """Resolve and register stream URL for a camera."""
        if camera_id not in self.camera_sources:
            raise ValueError(f"Unknown camera ID: {camera_id}")

        url = self._resolve_youtube_url(self.camera_sources[camera_id])
        with self.locks[camera_id]:
            self.connections[camera_id] = {"url": url, "status": "connected"}
        print(f"[CameraManager] Connected {camera_id} -> {url[:60]}...")
        return url

    def disconnect_camera(self, camera_id):
        """Mark camera as disconnected."""
        with self.locks[camera_id]:
            if camera_id in self.connections:
                self.connections[camera_id]["status"] = "disconnected"
        print(f"[CameraManager] Disconnected {camera_id}")

    def get_camera_status(self, camera_id):
        """Return connection status."""
        with self.locks[camera_id]:
            return self.connections.get(camera_id, {"status": "not connected"})

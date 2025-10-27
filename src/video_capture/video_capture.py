# module1/src/video_capture/video_capture.py
import cv2
import threading
import queue
import time

class VideoCapture:
    """Handles concurrent capture from multiple YouTube-based cameras."""

    def __init__(self, camera_manager, buffer_size=10):
        self.camera_manager = camera_manager
        self.buffer_size = buffer_size
        self.frame_buffers = {}
        self.capture_threads = {}
        self.running = {}

    def _capture_loop(self, camera_id, stream_url):
        cap = cv2.VideoCapture(stream_url)
        if not cap.isOpened():
            print(f"[VideoCapture] Failed to open stream for {camera_id}")
            return

        print(f"[VideoCapture] Started capture for {camera_id}")
        frame_queue = queue.Queue(maxsize=self.buffer_size)
        self.frame_buffers[camera_id] = frame_queue
        self.running[camera_id] = True

        while self.running[camera_id]:
            ret, frame = cap.read()
            if not ret:
                print(f"[VideoCapture] Stream ended for {camera_id}")
                break
            if frame_queue.full():
                frame_queue.get_nowait()
            frame_queue.put(frame)
            time.sleep(0.03)  # approx 30 fps

        cap.release()
        print(f"[VideoCapture] Capture stopped for {camera_id}")

    def start_capture(self, camera_id):
        """Begin threaded video capture."""
        stream_url = self.camera_manager.connect_camera(camera_id)
        thread = threading.Thread(target=self._capture_loop,
                                  args=(camera_id, stream_url),
                                  daemon=True)
        self.capture_threads[camera_id] = thread
        thread.start()

    def stop_capture(self, camera_id):
        """Stop capture and disconnect camera."""
        self.running[camera_id] = False
        self.camera_manager.disconnect_camera(camera_id)

    def get_frame(self, camera_id):
        """Fetch the latest frame from buffer (non-blocking)."""
        buf = self.frame_buffers.get(camera_id)
        if buf and not buf.empty():
            return buf.get()
        return None

    def get_camera_status(self, camera_id):
        return self.camera_manager.get_camera_status(camera_id)

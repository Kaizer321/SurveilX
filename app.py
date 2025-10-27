# module1/app.py
import asyncio
import logging
import os
import time
from typing import Dict, List
from datetime import datetime
from datetime import datetime

import cv2
import time
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
import numpy as np
import io

from config.settings import settings
from src.video_capture.camera_manager import CameraManager
from src.video_capture.video_capture import VideoCapture
from src.metadata.db_manager import DatabaseManager
from src.metadata.extractor import MetadataExtractor
from src.vector_store import chroma_store
from src.vector_store.clip_embedder import embed_image_bgr
from src.preprocessing.video_preprocessor import VideoPreprocessor

app = FastAPI(title="SurveilX Web")

# Camera infrastructure shared by endpoints
cam_manager = CameraManager(settings.CAMERA_SOURCES)
video_capture = VideoCapture(cam_manager)
# Background embedding pipeline state
db_manager = DatabaseManager()
extractors: Dict[str, MetadataExtractor] = {}
embed_tasks: Dict[str, asyncio.Task] = {}
preprocessor = VideoPreprocessor(target_resolution=(320, 200), target_fps=10)

# Simple log broadcaster
class LogBroadcaster(logging.Handler):
    def __init__(self):
        super().__init__()
        self.queues: List[asyncio.Queue] = []

    def add_listener(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self.queues.append(q)
        return q

    def remove_listener(self, q: asyncio.Queue):
        try:
            self.queues.remove(q)
        except ValueError:
            pass

    def emit(self, record: logging.LogRecord):
        msg = self.format(record)
        for q in list(self.queues):
            # put_nowait; ignore full queues
            try:
                q.put_nowait(msg)
            except Exception:
                pass

broadcaster = LogBroadcaster()
formatter = logging.Formatter("[%(levelname)s] %(asctime)s %(name)s: %(message)s")
broadcaster.setFormatter(formatter)
class GuiLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        name = record.name
        msg = record.getMessage()
        # Only show our app's 'frame <file> saved' logs in GUI
        if name.startswith("web") and msg.startswith("frame "):
            return True
        return False

        
broadcaster.addFilter(GuiLogFilter())
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)

# Ensure terminal stays mostly quiet (WARNING+) for general logs
_console_warn = logging.StreamHandler()
_console_warn.setLevel(logging.WARNING)
_console_warn.setFormatter(formatter)
root_logger.addHandler(_console_warn)

# Add an INFO console handler only for uvicorn.* so 'running on ...' shows
class _UvicornOnly(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # Allow select uvicorn status lines; hide 'Uvicorn running on' and all access logs
        if not record.name.startswith("uvicorn.error"):
            return False
        m = record.getMessage()
        return (
            ("Started server process" in m)
            or ("Application startup complete" in m)
        )

_console_uvicorn_info = logging.StreamHandler()
_console_uvicorn_info.setLevel(logging.INFO)
_console_uvicorn_info.setFormatter(formatter)
_console_uvicorn_info.addFilter(_UvicornOnly())
root_logger.addHandler(_console_uvicorn_info)

# Module logger for web app
logger = logging.getLogger("web")
logger.setLevel(logging.INFO)
# Send to GUI only; keep out of terminal
logger.addHandler(broadcaster)
logger.propagate = False

# Tame noisy third-party loggers# Allow uvicorn logs to propagate so GUI can see them
for ln in ["uvicorn", "uvicorn.error", "uvicorn.access"]:
    lg = logging.getLogger(ln)
    lg.propagate = True

for noisy in [
    "asyncio",
    "httpx",
    "sqlalchemy.engine",
]:
    logging.getLogger(noisy).setLevel(logging.WARNING)

# Mount static web folder
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
if not os.path.exists(WEB_DIR):
    os.makedirs(WEB_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
"""
Expose processed frames to the UI for thumbnails or previews
"""
try:
    from config.settings import settings as _st
    if os.path.isdir(_st.PROCESSED_DIR):
        app.mount("/processed", StaticFiles(directory=_st.PROCESSED_DIR), name="processed")
except Exception:
    pass

@app.on_event("startup")
async def startup_event():
    # Start capture for all cameras
    for cid in cam_manager.discover_cameras():
        try:
            video_capture.start_capture(cid)
            logger.info(f"Started camera {cid}")
        except Exception as e:
            logger.exception(f"Failed to start camera {cid}: {e}")
    # Prepare extractors and start per-camera embedding workers
    for cid in cam_manager.discover_cameras():
        extractors[cid] = MetadataExtractor(cid)
        if cid not in embed_tasks:
            embed_tasks[cid] = asyncio.create_task(capture_worker(cid))

@app.on_event("shutdown")
async def shutdown_event():
    # Stop all cameras
    for cid in cam_manager.discover_cameras():
        try:
            video_capture.stop_capture(cid)
            logger.info(f"Stopped camera {cid}")
        except Exception:
            pass
    # Cancel workers
    for cid, task in list(embed_tasks.items()):
        try:
            task.cancel()
        except Exception:
            pass
    embed_tasks.clear()

async def capture_worker(camera_id: str):
    """Per-camera worker that processes ~10 FPS, saves every 60th frame,
    writes structured metadata (SQL) and upserts embedding+metadata into Chroma.
    """
    frame_count = 0
    last_tick = 0.0
    while True:
        try:
            now = time.time()
            # throttle ~10 Hz
            if (now - last_tick) < 0.10:
                await asyncio.sleep(0.01)
                continue
            frame = video_capture.get_frame(camera_id)
            last_tick = now
            if frame is None:
                await asyncio.sleep(0.01)
                continue
            # Apply preprocessing for persistence and embeddings (grayscale+normalize, 320x200)
            processed = preprocessor.process_frame(frame)

            # Every 60th frame: persist artifacts and metadata
            if frame_count % 60 == 0:
                ts = datetime.utcnow()
                ts_str = ts.strftime('%Y%m%d_%H%M%S')
                filename = f"{camera_id}_{ts_str}_{frame_count}.jpg"
                out_path = os.path.join(settings.PROCESSED_DIR, filename)
                # Canonical ID used for both PostgreSQL and Chroma
                chroma_id = f"{camera_id}:{ts_str}:{frame_count}"
                try:
                    cv2.imwrite(out_path, processed)
                    logger.info(f"frame {filename} saved")
                except Exception as e:
                    logger.exception(f"Failed to write frame for {camera_id}: {e}")
                    await asyncio.sleep(0)
                # Extract structured metadata
                try:
                    md = extractors[camera_id].extract(processed, extra={"frame_index": frame_count})
                    vs = db_manager.insert_video_stream(camera_id=camera_id)
                    db_manager.insert_video_metadata(
                        frame_id=chroma_id,
                        timestamp=md["timestamp"],
                        camera_location=md["camera_location"],
                        resolution=md["resolution"],
                        metadata_json={
                            **(md.get("metadata_json") or {}),
                            "file_path": out_path,
                            "frame_index": frame_count,
                        },
                        video_stream_id=vs.id,
                    )
                except Exception:
                    # Log concise message without traceback/SQL
                    logger.warning(f"DB insert failed for {camera_id}")
                # Compute embedding and upsert to Chroma
                try:
                    chroma_meta = {
                        "camera_id": camera_id,
                        "camera_location": settings.CAMERA_LOCATIONS.get(camera_id, camera_id),
                        "timestamp_iso": ts.isoformat(),
                        "resolution": md.get("resolution") if isinstance(md, dict) else None,
                        "frame_index": frame_count,
                        "file_path": out_path,
                    }
                    embedding = embed_image_bgr(processed)
                    chroma_store.upsert_frame(
                        _id=chroma_id,
                        metadata=chroma_meta,
                        document=f"Frame {frame_count} from {camera_id} at {ts_str}",
                        embedding=embedding,
                    )
                    logger.info(f"[embed] Stored {filename} -> Chroma id={chroma_id}")
                except Exception:
                    # Log concise message without traceback
                    logger.warning(f"Chroma upsert failed for {camera_id}")

            frame_count += 1
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            break
        except Exception:
            # Avoid verbose tracebacks
            logger.warning(f"Worker error for {camera_id}")
            await asyncio.sleep(0.05)

@app.get("/", response_class=HTMLResponse)
async def index():
    # Serve the UI
    try:
        with open(os.path.join(WEB_DIR, "index.html"), "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h3>UI not found</h3>")

@app.get("/cameras")
async def list_cameras():
    cams = [
        {"id": cid, "name": settings.CAMERA_LOCATIONS.get(cid, cid)}
        for cid in cam_manager.discover_cameras()
    ]
    return JSONResponse({"cameras": cams})

@app.get("/stream/{camera_id}")
async def stream_camera(camera_id: str):
    if camera_id not in settings.CAMERA_SOURCES:
        raise HTTPException(status_code=404, detail="Unknown camera")

    boundary = "frame"

    async def frame_generator():
        while True:
            frame = video_capture.get_frame(camera_id)
            if frame is None:
                await asyncio.sleep(0.03)
                continue
            # Overlay timestamp and camera location on the frame
            try:
                overlay = frame.copy()
                h, w = frame.shape[:2]
                ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                location = settings.CAMERA_LOCATIONS.get(camera_id, camera_id)
                line1 = f"{location}"
                line2 = f"{ts}"
                # Box background
                box_w = min(w, 420)
                box_h = 50
                cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (0, 0, 0), thickness=-1)
                # Blend for translucency
                alpha = 0.4
                frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
                # Text
                cv2.putText(frame, line1, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(frame, line2, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)
            except Exception:
                pass
            ok, buf = cv2.imencode('.jpg', frame)
            if not ok:
                await asyncio.sleep(0.01)
                continue
            jpg_bytes = buf.tobytes()
            yield (
                b"--" + boundary.encode() + b"\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpg_bytes)).encode() + b"\r\n\r\n"
                + jpg_bytes + b"\r\n"
            )
            await asyncio.sleep(0.03)

    return StreamingResponse(frame_generator(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")

@app.get("/logs")
async def stream_logs():
    q = broadcaster.add_listener()

    async def event_stream():
        try:
            while True:
                msg = await q.get()
                data = f"data: {msg}\n\n"
                yield data.encode()
        except asyncio.CancelledError:
            pass
        finally:
            broadcaster.remove_listener(q)

    return StreamingResponse(event_stream(), media_type="text/event-stream")

# -------- Embedding/Chroma stats endpoints --------
try:
    from src.vector_store.chroma_store import get_collection  # lazily import; optional dependency

    @app.get("/api/embeddings/stats")
    async def embeddings_stats():
        # Be resilient: if anything fails, return zeros instead of 500
        try:
            col = get_collection()
        except Exception as e:
            logger.warning(f"Chroma unavailable: {e}")
            return JSONResponse({"count": 0, "latest": {"ids": [], "metadatas": [], "documents": []}})

        count = 0
        try:
            count = col.count()
        except Exception as e:
            logger.warning(f"Chroma count failed: {e}")

        try:
            # Use a conservative include set compatible with 0.5.x
            latest = col.get(limit=5, include=["metadatas", "documents"])  # ids included in result keys
            return JSONResponse({
                "count": count,
                "latest": {
                    "ids": latest.get("ids", []),
                    "metadatas": latest.get("metadatas", []),
                    "documents": latest.get("documents", []),
                }
            })
        except Exception as e:
            logger.warning(f"Chroma get failed: {e}")
            return JSONResponse({"count": count, "latest": {"ids": [], "metadatas": [], "documents": []}})

    @app.get("/api/embeddings/similar")
    async def embeddings_similar(base_id: str, k: int = 8):
        try:
            col = get_collection()
        except Exception as e:
            logger.warning(f"Chroma unavailable: {e}")
            return JSONResponse({"ids": [], "metadatas": [], "documents": [], "distances": []})

        # Fetch the base item's embedding
        try:
            base = col.get(ids=[base_id], include=["embeddings", "metadatas", "documents"])
            embs = base.get("embeddings")
            if not embs:
                return JSONResponse({"ids": [], "metadatas": [], "documents": [], "distances": []})
            emb = embs[0]
        except Exception as e:
            logger.warning(f"Chroma get base failed: {e}")
            return JSONResponse({"ids": [], "metadatas": [], "documents": [], "distances": []})

        # Query similar
        try:
            q = col.query(query_embeddings=[emb], n_results=max(1, min(k, 50)), include=["metadatas", "documents", "distances"])
            return JSONResponse({
                "ids": q.get("ids", [[]])[0] if isinstance(q.get("ids"), list) else q.get("ids", []),
                "metadatas": q.get("metadatas", [[]])[0] if isinstance(q.get("metadatas"), list) else q.get("metadatas", []),
                "documents": q.get("documents", [[]])[0] if isinstance(q.get("documents"), list) else q.get("documents", []),
                "distances": q.get("distances", [[]])[0] if isinstance(q.get("distances"), list) else q.get("distances", []),
            })
        except Exception as e:
            logger.warning(f"Chroma query failed: {e}")
            return JSONResponse({"ids": [], "metadatas": [], "documents": [], "distances": []})

    @app.post("/api/embeddings/search_image")
    async def embeddings_search_image(file: UploadFile = File(...), k: int = 12):
        try:
            col = get_collection()
        except Exception as e:
            logger.warning(f"Chroma unavailable: {e}")
            return JSONResponse({"ids": [], "metadatas": [], "documents": [], "distances": []})

        try:
            raw = await file.read()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            arr_rgb = np.array(img)
            arr_bgr = arr_rgb[:, :, ::-1]
            emb = embed_image_bgr(arr_bgr)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image: {e}")

        try:
            q = col.query(query_embeddings=[emb], n_results=max(1, min(k, 50)), include=["metadatas", "documents", "distances"])
            return JSONResponse({
                "ids": q.get("ids", [[]])[0] if isinstance(q.get("ids"), list) else q.get("ids", []),
                "metadatas": q.get("metadatas", [[]])[0] if isinstance(q.get("metadatas"), list) else q.get("metadatas", []),
                "documents": q.get("documents", [[]])[0] if isinstance(q.get("documents"), list) else q.get("documents", []),
                "distances": q.get("distances", [[]])[0] if isinstance(q.get("distances"), list) else q.get("distances", []),
            })
        except Exception as e:
            logger.warning(f"Chroma query failed: {e}")
            return JSONResponse({"ids": [], "metadatas": [], "documents": [], "distances": []})
except Exception:
    # Chroma not available; provide a stub endpoint
    @app.get("/api/embeddings/stats")
    async def embeddings_stats_stub():
        return JSONResponse({"count": 0, "latest": {"ids": [], "metadatas": [], "documents": []}})

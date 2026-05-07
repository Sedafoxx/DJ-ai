"""FastAPI server: DJ controls + audience request UI + SSE state stream."""
import asyncio
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

import library.db as db
from audio.engine import engine
from audio.analysis import load_for_playback, time_stretch_to_bpm
from brain.queue_engine import pick_next
from brain.learner import record_transition
from config import CROSSFADE_DURATION

app = FastAPI(title="DJ-AI")

STATIC_DIR = Path(__file__).parent.parent / "static"

# ── State ────────────────────────────────────────────────────────────────────

_request_queue: list[dict] = []
_prev_track: dict | None = None
_prev_play_start: float = 0.0

# Auto-DJ
_auto_dj_enabled: bool = False
_auto_dj_b_queued: bool = False   # True while deck B is being loaded by monitor
_deck_b_loading: bool = False
PRE_LOAD_THRESHOLD = 60.0          # seconds before end → start loading deck B


def _load_and_play_deck_b(track: dict):
    global _prev_track, _prev_play_start, _deck_b_loading, _auto_dj_b_queued
    _deck_b_loading = True
    try:
        audio = load_for_playback(track['path'])
        stretch = 1.0
        if engine.deck_a.bpm > 0 and track.get('bpm', 0) > 0:
            stretch = engine.deck_a.bpm / track['bpm']
            if abs(stretch - 1.0) > 0.01:
                audio = time_stretch_to_bpm(audio, track['bpm'], engine.deck_a.bpm)
        engine.deck_b.load(audio, track, bpm_stretch=stretch)
        engine.deck_b.play()
        _prev_track = track
        _prev_play_start = time.time()
    except Exception as e:
        print(f"Error loading track: {e}")
    finally:
        _deck_b_loading = False
        _auto_dj_b_queued = False


def _on_deck_finished(deck_name: str):
    """Called when a deck runs out of audio. Auto-load next track."""
    if deck_name == 'A':
        # Record transition feedback
        if _prev_track and engine.deck_b.track_id:
            elapsed = time.time() - _prev_play_start
            record_transition(
                engine.deck_a.track_id,
                engine.deck_b.track_id,
                elapsed,
                engine.deck_b.duration_samples / 44100,
            )
        engine.swap_decks()
        _queue_next()


def _queue_next():
    current = engine.deck_a.track_info
    if not current:
        return
    next_track = pick_next(current, _request_queue or None)
    if _request_queue:
        _request_queue.pop(0)
    if next_track:
        threading.Thread(target=_load_and_play_deck_b, args=(next_track,), daemon=True).start()


def _on_transition_complete():
    """After auto-transition: A is now former B. Auto-load next to B."""
    _queue_next()


def _auto_dj_monitor():
    """Background thread: watches deck A remaining time, fires transitions automatically."""
    global _auto_dj_b_queued
    while True:
        time.sleep(0.5)
        try:
            if not _auto_dj_enabled:
                continue
            if not engine.deck_a.is_playing:
                continue
            if engine._auto_transition.active:
                continue

            remaining = engine.deck_a.remaining_seconds
            trans_duration = engine._auto_transition.duration
            transition_threshold = trans_duration + 1.0

            # Pre-load deck B early so time-stretch finishes before transition
            if (remaining < PRE_LOAD_THRESHOLD
                    and engine.deck_b.audio is None
                    and not _deck_b_loading
                    and not _auto_dj_b_queued):
                _auto_dj_b_queued = True
                _queue_next()

            # Fire transition when close enough to end
            if (remaining <= transition_threshold
                    and engine.deck_b.audio is not None
                    and not engine._auto_transition.active):
                engine.auto_transition()

        except Exception as e:
            print(f"Auto-DJ monitor error: {e}")


threading.Thread(target=_auto_dj_monitor, daemon=True).start()

engine.on_deck_finished = _on_deck_finished
engine.on_transition_complete = _on_transition_complete


# ── Startup ───────────────────────────────────────────────────────────────────

@app.on_event("startup")
def startup():
    db.init_db()
    engine.start()


@app.on_event("shutdown")
def shutdown():
    engine.stop()


# ── Pages ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def dj_panel():
    return (STATIC_DIR / "dj.html").read_text(encoding="utf-8")


@app.get("/request", response_class=HTMLResponse)
def request_page():
    return (STATIC_DIR / "request.html").read_text(encoding="utf-8")


# ── SSE state stream ──────────────────────────────────────────────────────────

def _build_state() -> dict:
    state = engine.state()
    state['requests'] = db.get_pending_requests()
    state['auto_dj'] = _auto_dj_enabled
    state['deck_b_loading'] = _deck_b_loading
    trans_threshold = engine._auto_transition.duration + 1.0
    remaining = engine.deck_a.remaining_seconds
    state['next_transition_in'] = max(0.0, remaining - trans_threshold) if engine.deck_a.is_playing else -1
    return state


@app.get("/api/state/stream")
async def state_stream():
    import json
    async def generator():
        while True:
            yield {"data": json.dumps(_build_state())}
            await asyncio.sleep(0.25)
    return EventSourceResponse(generator())


@app.get("/api/state")
def get_state():
    state = _build_state()
    return state


# ── Deck controls ─────────────────────────────────────────────────────────────

class LoadRequest(BaseModel):
    track_id: int
    deck: str = 'a'  # 'a' or 'b'


@app.post("/api/deck/load")
def load_track(req: LoadRequest):
    track = db.get_track(req.track_id)
    if not track:
        raise HTTPException(404, "Track not found")
    deck = engine.deck_a if req.deck.lower() == 'a' else engine.deck_b

    def _load():
        audio = load_for_playback(track['path'])
        if req.deck.lower() == 'b' and engine.deck_a.bpm > 0 and track.get('bpm', 0) > 0:
            audio = time_stretch_to_bpm(audio, track['bpm'], engine.deck_a.bpm)
        deck.load(audio, track)
    threading.Thread(target=_load, daemon=True).start()
    return {"ok": True, "track": track}


@app.post("/api/deck/{deck}/play")
def deck_play(deck: str):
    d = engine.deck_a if deck.lower() == 'a' else engine.deck_b
    d.play()
    return {"ok": True}


@app.post("/api/deck/{deck}/pause")
def deck_pause(deck: str):
    d = engine.deck_a if deck.lower() == 'a' else engine.deck_b
    d.pause()
    return {"ok": True}


@app.post("/api/deck/{deck}/cue")
def deck_cue(deck: str):
    d = engine.deck_a if deck.lower() == 'a' else engine.deck_b
    d.cue()
    return {"ok": True}


class VolumeRequest(BaseModel):
    value: float  # 0.0–1.5


@app.post("/api/deck/{deck}/volume")
def deck_volume(deck: str, req: VolumeRequest):
    d = engine.deck_a if deck.lower() == 'a' else engine.deck_b
    d.volume = max(0.0, min(1.5, req.value))
    return {"ok": True}


class EQRequest(BaseModel):
    low: float = 1.0
    mid: float = 1.0
    high: float = 1.0


@app.post("/api/deck/{deck}/eq")
def deck_eq(deck: str, req: EQRequest):
    d = engine.deck_a if deck.lower() == 'a' else engine.deck_b
    d.eq.low_gain = max(0.0, min(2.0, req.low))
    d.eq.mid_gain = max(0.0, min(2.0, req.mid))
    d.eq.high_gain = max(0.0, min(2.0, req.high))
    return {"ok": True}


class CrossfaderRequest(BaseModel):
    value: float  # 0.0–1.0


@app.post("/api/crossfader")
def set_crossfader(req: CrossfaderRequest):
    engine.crossfader = max(0.0, min(1.0, req.value))
    return {"ok": True}


class TransitionRequest(BaseModel):
    duration: Optional[float] = CROSSFADE_DURATION


@app.post("/api/transition/start")
def start_transition(req: TransitionRequest):
    if engine.deck_b.audio is None:
        _queue_next()
    engine.auto_transition(req.duration)
    return {"ok": True}


@app.post("/api/transition/swap")
def swap_decks():
    engine.swap_decks()
    return {"ok": True}


# ── Auto-DJ ──────────────────────────────────────────────────────────────────

class AutoDJRequest(BaseModel):
    enabled: bool
    duration: Optional[float] = None  # crossfade duration override


@app.post("/api/auto-dj")
def set_auto_dj(req: AutoDJRequest):
    global _auto_dj_enabled
    _auto_dj_enabled = req.enabled
    if req.duration:
        engine._auto_transition.duration = req.duration
    if _auto_dj_enabled and engine.deck_a.is_playing and engine.deck_b.audio is None:
        _queue_next()
    return {"ok": True, "enabled": _auto_dj_enabled}


# ── Library ───────────────────────────────────────────────────────────────────

@app.get("/api/library")
def library_list():
    return db.get_all_tracks()


@app.get("/api/library/search")
def library_search(q: str = ''):
    if not q:
        return db.get_all_tracks()
    return db.search_tracks(q)


# ── Queue ─────────────────────────────────────────────────────────────────────

@app.get("/api/queue/next")
def queue_next():
    current = engine.deck_a.track_info
    if not current:
        raise HTTPException(400, "No track on deck A")
    next_track = pick_next(current)
    return next_track or {}


@app.post("/api/queue/load-next")
def load_next():
    current = engine.deck_a.track_info
    if not current:
        raise HTTPException(400, "No track on deck A")
    next_track = pick_next(current, _request_queue or None)
    if not next_track:
        raise HTTPException(404, "No suitable next track found")
    threading.Thread(target=_load_and_play_deck_b, args=(next_track,), daemon=True).start()
    return {"ok": True, "track": next_track}


# ── Song requests ─────────────────────────────────────────────────────────────

class SongRequestBody(BaseModel):
    query: str


@app.post("/api/request")
def submit_request(body: SongRequestBody):
    if not body.query.strip():
        raise HTTPException(400, "Empty query")
    req_id = db.add_request(body.query.strip())
    matches = db.search_tracks(body.query.strip())
    return {"id": req_id, "matches": matches[:5]}


@app.get("/api/requests")
def list_requests():
    return db.get_pending_requests()


class ApproveRequest(BaseModel):
    track_id: int


@app.post("/api/request/{req_id}/approve")
def approve_request(req_id: int, body: ApproveRequest):
    track = db.get_track(body.track_id)
    if not track:
        raise HTTPException(404, "Track not found")
    db.update_request(req_id, 'approved', body.track_id)
    _request_queue.append(track)
    return {"ok": True}


@app.post("/api/request/{req_id}/reject")
def reject_request(req_id: int):
    db.update_request(req_id, 'rejected')
    return {"ok": True}


# ── Library scan ──────────────────────────────────────────────────────────────

_scan_progress = {"running": False, "current": 0, "total": 0, "file": ""}


@app.post("/api/scan")
def trigger_scan(background_tasks: BackgroundTasks, force: bool = False):
    if _scan_progress["running"]:
        return {"ok": False, "msg": "Scan already running"}

    def _run():
        from library.scanner import scan_library
        _scan_progress["running"] = True

        def cb(cur, tot, path):
            _scan_progress.update({"current": cur, "total": tot, "file": path})

        scan_library(force_rescan=force, progress_cb=cb)
        _scan_progress["running"] = False

    background_tasks.add_task(_run)
    return {"ok": True, "msg": "Scan started"}


@app.get("/api/scan/progress")
def scan_progress():
    return _scan_progress

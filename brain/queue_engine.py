"""
Next-track selector. Scores candidates by:
- BPM proximity (primary)
- Harmonic compatibility (Camelot wheel)
- Energy arc (gradual build/drop)
- Learned transition score
- Play history (avoid repeats)
"""
from __future__ import annotations
import random
import library.db as db
from audio.analysis import are_harmonically_compatible
from config import BPM_MATCH_TOLERANCE


def score_candidate(current: dict, candidate: dict) -> float:
    score = 0.0

    # BPM proximity (0–0.4)
    bpm_diff = abs(current.get('bpm', 0) - candidate.get('bpm', 0))
    bpm_score = max(0.0, 1.0 - (bpm_diff / BPM_MATCH_TOLERANCE))
    score += bpm_score * 0.4

    # Harmonic compatibility (0–0.3)
    if are_harmonically_compatible(current.get('key', ''), candidate.get('key', '')):
        score += 0.3

    # Energy continuity: prefer similar or slightly higher energy (0–0.2)
    curr_energy = current.get('energy', 0.5)
    cand_energy = candidate.get('energy', 0.5)
    energy_diff = abs(curr_energy - cand_energy)
    score += max(0.0, 1.0 - energy_diff * 2) * 0.2

    # Learned transition score (0–0.1)
    if current.get('id') and candidate.get('id'):
        learned = db.get_transition_score(current['id'], candidate['id'])
        score += learned * 0.1

    return score


def pick_next(current_track: dict, queue_overrides: list[dict] | None = None) -> dict | None:
    """
    Returns best next track dict.
    queue_overrides: approved request tracks inserted at front.
    """
    if queue_overrides:
        return queue_overrides[0]

    bpm = current_track.get('bpm', 120)
    key = current_track.get('key', '')
    current_id = current_track.get('id', -1)

    candidates = db.get_candidates(bpm, key, BPM_MATCH_TOLERANCE, exclude_id=current_id)

    if not candidates:
        # Fallback: any track
        all_tracks = db.get_all_tracks()
        candidates = [t for t in all_tracks if t['id'] != current_id]

    if not candidates:
        return None

    scored = sorted(candidates, key=lambda c: score_candidate(current_track, c), reverse=True)
    # Top 3 with small randomness to avoid predictability
    top = scored[:3]
    return random.choice(top)


def get_spotify_suggestions(current_track: dict, sp_client) -> list[dict]:
    """Fetch Spotify recommendations and match against local library."""
    if not sp_client:
        return []

    spotify_id = current_track.get('spotify_id', '')
    if not spotify_id:
        return []

    try:
        recs = sp_client.recommendations(seed_tracks=[spotify_id], limit=10)
        names = [(t['artists'][0]['name'], t['name']) for t in recs['tracks']]
        results = []
        for artist, title in names:
            matches = db.search_tracks(title)
            for m in matches:
                if artist.lower() in m.get('artist', '').lower():
                    results.append(m)
                    break
        return results
    except Exception:
        return []

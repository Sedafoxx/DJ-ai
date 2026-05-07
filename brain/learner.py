"""
Feedback loop: score completed transitions, update transition table.
Score based on how long the mix ran before skip/manual override.
"""
import library.db as db


def record_transition(track_a_id: int, track_b_id: int, duration_played: float, total_duration: float):
    """
    Score = fraction of track_b played before it was skipped.
    Full play = 1.0 (great transition), immediate skip = 0.0 (bad).
    """
    if not track_a_id or not track_b_id:
        return
    score = min(1.0, duration_played / max(total_duration, 1.0))
    db.upsert_transition(track_a_id, track_b_id, score)
    db.record_play(track_b_id)

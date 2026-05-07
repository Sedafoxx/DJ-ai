"""Spotify API client wrapper."""
import os
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
from config import SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET

_sp = None


def get_spotify():
    global _sp
    if _sp is not None:
        return _sp
    if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
        return None
    try:
        auth = SpotifyClientCredentials(
            client_id=SPOTIFY_CLIENT_ID,
            client_secret=SPOTIFY_CLIENT_SECRET,
        )
        _sp = spotipy.Spotify(auth_manager=auth)
        return _sp
    except Exception as e:
        print(f"Spotify init failed: {e}")
        return None


def enrich_track(track: dict) -> str | None:
    """Find Spotify ID for a local track. Returns spotify_id or None."""
    sp = get_spotify()
    if not sp:
        return None
    try:
        q = f"artist:{track['artist']} track:{track['title']}"
        results = sp.search(q=q, type='track', limit=1)
        items = results['tracks']['items']
        if items:
            return items[0]['id']
    except Exception:
        pass
    return None


def get_audio_features(spotify_id: str) -> dict | None:
    sp = get_spotify()
    if not sp or not spotify_id:
        return None
    try:
        feats = sp.audio_features([spotify_id])
        return feats[0] if feats else None
    except Exception:
        return None

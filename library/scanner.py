"""Library scanner: walk LIBRARY_PATH, analyze all MP3s, populate DB."""
import os
import re
from pathlib import Path
from mutagen.mp3 import MP3
from mutagen.id3 import ID3NoHeaderError

import library.db as db
from audio.analysis import detect_bpm, detect_key, detect_energy
from config import LIBRARY_PATH

KNOWN_PREFIXES = [
    r'^spotidownloader\.com\s*-\s*',
    r'^spotifydown\.com\s*-\s*',
    r'^soundloadmate\.com\s*-\s*',
    r'^premiere[_:\s]+',
    r'^klickaud\s*-\s*',
]
_PREFIX_RE = re.compile('|'.join(KNOWN_PREFIXES), re.IGNORECASE)


def _parse_filename(filename: str) -> tuple[str, str]:
    name = Path(filename).stem
    name = _PREFIX_RE.sub('', name).strip()

    # Strip trailing download site suffixes
    name = re.sub(r'\s*[-_]\s*(SoundLoadMate|KLICKAUD|SpotiDown).*$', '', name, flags=re.IGNORECASE)

    parts = re.split(r'\s+[-–]\s+', name, maxsplit=1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return '', name.strip()


def _read_id3(path: str) -> tuple[str, str, str]:
    try:
        from mutagen.id3 import ID3
        tags = ID3(path)
        artist = str(tags.get('TPE1', ''))
        title = str(tags.get('TIT2', ''))
        album = str(tags.get('TALB', ''))
        return artist, title, album
    except Exception:
        return '', '', ''


def scan_library(force_rescan: bool = False, progress_cb=None):
    """Scan LIBRARY_PATH and store all tracks in DB. progress_cb(current, total, path)."""
    db.init_db()

    mp3_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(LIBRARY_PATH)
        for f in files
        if f.lower().endswith('.mp3')
    ]

    total = len(mp3_files)
    print(f"Found {total} MP3 files")

    for i, path in enumerate(mp3_files):
        if progress_cb:
            progress_cb(i + 1, total, path)

        if not force_rescan and db.track_exists(path):
            continue

        try:
            filename = os.path.basename(path)
            artist, title, album = _read_id3(path)

            if not artist or not title:
                fa, ft = _parse_filename(filename)
                if not artist:
                    artist = fa
                if not title:
                    title = ft

            try:
                mp3 = MP3(path)
                duration = mp3.info.length
            except Exception:
                duration = 0.0

            print(f"  [{i+1}/{total}] Analyzing: {artist} - {title}")
            bpm = detect_bpm(path)
            key = detect_key(path)
            energy = detect_energy(path)

            db.upsert_track(
                path=path,
                filename=filename,
                artist=artist,
                title=title,
                album=album,
                bpm=bpm,
                key=key,
                energy=energy,
                duration=duration,
            )

        except Exception as e:
            print(f"  ERROR {filename}: {e}")

    print("Scan complete.")

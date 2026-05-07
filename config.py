import os
from dotenv import load_dotenv

load_dotenv()

LIBRARY_PATH = os.getenv("LIBRARY_PATH", r"C:\Users\dchy\Music\DJ Library")
DB_PATH = os.getenv("DB_PATH", "data/library.db")

SPOTIFY_CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID", "")
SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET", "")

SAMPLE_RATE = 44100
CHANNELS = 2
BUFFER_SIZE = 2048

CROSSFADE_DURATION = 8.0      # seconds
BPM_MATCH_TOLERANCE = 12.0    # max BPM diff for auto-queue

# EQ crossover frequencies
EQ_LOW_FREQ = 250
EQ_HIGH_FREQ = 2500

HOST = "0.0.0.0"
PORT = 8765

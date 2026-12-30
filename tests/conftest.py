import os
import sys
from pathlib import Path

# Headless pygame (no window) and make `src` importable when running pytest from the repo root.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

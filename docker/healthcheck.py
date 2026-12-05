"""Container health check: healthy if the dashboard or the API answers (the image runs either)."""

import sys
import urllib.request

for url in ("http://127.0.0.1:8501/_stcore/health", "http://127.0.0.1:8000/health"):
    try:
        with urllib.request.urlopen(url, timeout=4):
            sys.exit(0)
    except OSError:
        continue
sys.exit(1)

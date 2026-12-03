"""Small helpers."""
import time


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def crop(e, half):
    """Centre window of 2*half x 2*half tokens (the tower sits between the 4 centre tokens).
    half=2 -> 4 x 4 tokens = 640 m."""
    c = e.shape[-1] // 2
    return e[..., c - half:c + half, c - half:c + half]

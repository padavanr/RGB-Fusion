from pathlib import Path
import math
import subprocess
from fractions import Fraction

# Exact integer lattices for the camera rates supported by this opt-in path.
# Unsupported, unverified, unusually long, or variable-rate inputs keep the
# original ffmpeg path. There is NO estimate of inter-camera recording offsets.
RATES = (24, 25, 30, 50, 60)
CLOCK = 6_000_000
KEY = 'mamma_cfr_rate'
ALGORITHM = 'nearest-cfr-half-up-v1'


def verify_cfr(path, metadata, *, timeout=4.0):
    """Bounded real decoded timestamp proof; nominal FPS alone is insufficient."""
    from .video import _probe_header, _probe_frames
    try:
        rate = metadata['fps']
        count = metadata['frames']
        if rate not in RATES or not 1 <= count <= 6000:
            return None
        rate = int(rate)
        stream, _ = _probe_header(Path(path), timeout)
        step_tolerance = float(Fraction(stream['time_base'])) + 2e-6
        _, points, duration = _probe_frames(Path(path), rate, timeout)
        if len(points) != count or any(b <= a for a,b in zip(points,points[1:])):
            return None
        errors = [value - i/rate for i,value in enumerate(points)]
        if (max(errors)-min(errors) > step_tolerance or
                abs(float(metadata['duration'])-count/rate) > step_tolerance*2):
            return None
        return rate
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return None


def ticks(seconds):
    if not math.isfinite(seconds):
        raise ValueError('Invalid camera timeline time.')
    return round(seconds*CLOCK)


def nearest_index(rate, time_ticks, count):
    if rate not in RATES or count < 1:
        raise ValueError('Unverified CFR camera timing.')
    step=CLOCK//rate
    # Positive half ties always select the later captured frame.
    return min(count-1, max(0, (time_ticks+step//2)//step))


def ffmpeg_nearest_filter(rate, start):
    if rate not in RATES:
        raise ValueError('Unverified CFR camera timing.')
    step=CLOCK//rate
    delta=(CLOCK//30-step)//2-1
    # Derive the resampling lattice from source frame number, not rounded
    # input PTS. The real PTS were verified to lie on that lattice above.
    # Shift rounding window to the midpoint of the source frame interval.
    # One tick handles half-up consistently. Pad exactly one last clone to
    # allow the valid half-open common interval to reach the final sample.
    return (f'tpad=stop=1:stop_mode=clone,settb=expr=1/{CLOCK},'
            f'setpts=N*{step}-{ticks(start)}+({delta}),'
            'fps=30:start_time=0:round=near:eof_action=pass,')

#!/usr/bin/env python3
"""Builds the Jamuary player from whatever is in jams/.

Usage: python3 build.py [--out dist] [--jams jams] [--today 2027-01-16] [--preview "text"]
Needs ffmpeg and numpy. Uploads are never changed: the site gets its own levelled copies.
"""
import argparse, datetime, json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

YEAR = 2027
TARGET = -17        # loudness every jam is moved towards, in LUFS
MAX_BOOST = 12      # quiet jams stay a little quiet, and their hiss stays down
AUDIO = {".mp3", ".wav", ".m4a", ".aif", ".aiff", ".flac", ".ogg"}
RATE = 22050
HERE = Path(__file__).resolve().parent


def ff(*args):
    return subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-y", *args], capture_output=True, check=True)


def parse_name(name):
    """010127-head nod.mp3 -> (1, 'head nod'). '1 head nod.mp3' and '01-head nod.mp3' work too."""
    stem = Path(name).stem.strip()
    m = re.match(r"(\d{2})01(?:\d{4}|\d{2})(?!\d)[\s._-]*(.*)", stem) or re.match(r"(\d{1,2})(?!\d)[\s._-]+(.*)", stem)
    if not m or not 1 <= int(m[1]) <= 31:
        return None
    return int(m[1]), m[2].strip() or "untitled"


def read_notes():
    """notes.txt lines such as '7: tape loop and one synth'."""
    out, f = {}, HERE / "notes.txt"
    for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        m = re.match(r"\s*(\d{1,2})\s*:\s*(.+)", line)
        if m:
            out[int(m[1])] = m[2].strip()
    return out


def upload_note(path):
    """The message typed in GitHub's upload box, unless it is one GitHub wrote."""
    r = subprocess.run(["git", "log", "--diff-filter=A", "--format=%s", "-1", "--", str(path)],
                       capture_output=True, text=True, cwd=HERE)
    s = r.stdout.strip()
    return "" if re.match(r"(add files via upload|initial commit|(add|create|update|delete|rename|merge|revert)\b)", s, re.I) else s


def analyse(path):
    """Two bars a second: how loud it is, and how bright (0 all bass, 99 all treble)."""
    raw = ff("-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-").stdout
    x = np.frombuffer(raw, np.float32)
    n = int(np.clip(len(x) / RATE * 2, 40, 600))
    peaks, tone = [], []
    freqs = np.fft.rfftfreq(2048, 1 / RATE)
    keep = freqs > 30
    logf = np.log2(freqs[keep])
    for part in np.array_split(x, n):
        peaks.append(float(np.sqrt(np.mean(part ** 2))) if len(part) else 0.0)
        frames = part[: len(part) // 2048 * 2048].reshape(-1, 2048)
        if not len(frames):
            frames = np.pad(part, (0, 2048 - len(part)))[None]
        mag = np.abs(np.fft.rfft(frames * np.hanning(2048), axis=1)).mean(0)[keep]
        c = float((mag * logf).sum() / (mag.sum() + 1e-9))
        tone.append(int(np.clip((c - 7.6) / (10.9 - 7.6), 0, 1) * 99))
    p = np.array(peaks)
    p = (p / (p.max() or 1)) ** 0.7
    return len(x) / RATE, [int(v * 99) for v in p], tone


def groove(path):
    """Tempo, where the beat falls, and the bars worth sampling, for the effects and the jam maker."""
    raw = ff("-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-").stdout
    x = np.frombuffer(raw, np.float32)
    hop, size = 128, 1024
    n = max(1, (len(x) - size) // hop)
    lo, hi = np.zeros(n), np.zeros(n)
    f = np.fft.rfftfreq(size, 1 / RATE)
    for a in range(0, n, 4000):
        b = min(n, a + 4000)
        w = np.lib.stride_tricks.sliding_window_view(x[a * hop:(b - 1) * hop + size], size)[::hop]
        m = np.abs(np.fft.rfft(w * np.hanning(size), axis=1))
        lo[a:b], hi[a:b] = m[:, f < 160].mean(1), m[:, f > 1500].mean(1)
    def rise(e):
        e = np.log1p(e / (e.mean() + 1e-9) * 3)
        return np.maximum(0, np.diff(e, prepend=e[:1]))
    kick, tick = rise(lo), rise(hi)
    r = kick + tick
    t = (np.arange(n) * hop + size / 2) / RATE
    z = r - r.mean()
    spec = np.fft.rfft(z, 2 * n)
    ac = np.fft.irfft(spec * np.conj(spec))
    lags = np.arange(int(60 / 170 * RATE / hop), int(60 / 75 * RATE / hop) + 1)
    lags = lags[lags * 2 < n]
    if not len(lags):
        return dict(beat=0.5, off=0, kit=[])
    rough = 60 * RATE / hop / lags[int(np.argmax([ac[l] + 0.5 * ac[2 * l] for l in lags]))]
    def pull(bpm):
        v = np.exp(-2j * np.pi * t * bpm / 60)
        return abs((r * v).sum()) + 0.5 * abs((r * v ** 2).sum()), v
    tries = np.arange(rough * 0.97, rough * 1.03, 0.05)
    scores = [pull(b)[0] for b in tries]
    bpm = float(tries[int(np.argmax(scores))])
    if pull(round(bpm))[0] > 0.93 * max(scores):  # most jams are made at a whole tempo
        bpm = float(round(bpm))
    beat = 60 / bpm
    off = float((-np.angle((r * pull(bpm)[1]).sum()) / (2 * np.pi)) % 1 * beat)
    at = lambda e, a, d: float(e[(t >= a) & (t < a + d)].sum())
    beats = np.arange(off, len(x) / RATE - beat, beat)
    if len(beats) >= 8:  # the bar starts where the low end hits hardest
        off += int(np.argmax([sum(at(kick, b - .03, .09) for b in beats[k::4]) for k in range(4)])) * beat
    bars, step = [], beat / 2
    for a in np.arange(off, len(x) / RATE - 4 * beat, 4 * beat):
        part = x[int(a * RATE):int((a + 4 * beat) * RATE)]
        rms = float(np.sqrt((part ** 2).mean()))
        k = [at(kick, a + i * step - .03, .1) for i in range(8)]
        h = [at(tick, a + i * step - .03, .1) for i in range(8)]
        bars.append((rms * (1 + sum(k) + sum(h)), rms, a, k, h))
    bars = [b for b in bars if b[1] > 0.4 * max(v[1] for v in bars)]
    best = sorted(sorted(bars, reverse=True)[:12], key=lambda b: b[2])
    whole = lambda v: [int(99 * i / (max(v) or 1)) for i in v]
    return dict(beat=round(beat, 5), off=round(off, 3), kit=[[round(b[2], 3), whole(b[3]), whole(b[4])] for b in best])


def sleeves(jams):
    """Gives each jam a museum object: smooth ones for bassy jams, spiky ones for bright jams, none used twice."""
    objects = json.loads((HERE / "assets" / "objects.json").read_text(encoding="utf-8"))
    free = list(range(len(objects)))
    for j in jams:  # in day order, so a new jam never changes an earlier sleeve
        bright = sum(p * t for p, t in zip(j["peaks"], j["tone"])) / (sum(j["peaks"]) or 1)
        want = np.clip((bright - 30) / (80 - 30), 0, 1) * (len(objects) - 1)
        n = min(free, key=lambda i: abs(i - want))
        free.remove(n)
        j["art"] = dict(objects[n], n=n + 1)
        del j["tone"]


def level(src, dst):
    log = ff("-i", str(src), "-vn", "-af", "ebur128", "-f", "null", "-").stderr.decode(errors="replace")
    found = re.findall(r"I:\s+(-?[\d.]+) LUFS", log)
    gain = min(TARGET - float(found[-1]), MAX_BOOST) if found else 0
    ff("-i", str(src), "-vn", "-map_metadata", "-1", "-af",
       f"volume={gain:.2f}dB,alimiter=limit=0.89:level=false", "-ar", "44100", "-b:a", "160k", str(dst))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="dist")
    a.add_argument("--jams", default=str(HERE / "jams"))
    a.add_argument("--today", default="")
    a.add_argument("--preview", default="")
    o = a.parse_args()
    out = Path(o.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    notes, jobs, problems = read_notes(), {}, []
    for f in sorted(Path(o.jams).iterdir()):
        if f.suffix.lower() not in AUDIO:
            continue
        got = parse_name(f.name)
        if not got:
            problems.append(f"{f.name}: start the file name with the date, such as 070127-title.mp3")
        elif got[0] in jobs:
            problems.append(f"{f.name}: day {got[0]} already has {jobs[got[0]][0].name}")
        else:
            jobs[got[0]] = (f, got[1])

    def one(item):
        day, (f, title) = item
        try:
            secs, peaks, tone = analyse(f)
            feel = groove(f)
            level(f, out / "audio" / f"{day:02}.mp3")
        except (subprocess.CalledProcessError, ValueError) as e:
            problems.append(f"{f.name}: could not be read as audio ({type(e).__name__})")
            return None
        return dict(day=day, title=title, note=notes.get(day) or upload_note(f), secs=round(secs, 1),
                    v=f.stat().st_size, peaks=peaks, tone=tone, **feel)

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        jams = [j for j in pool.map(one, sorted(jobs.items())) if j]
    sleeves(jams)
    shutil.copytree(HERE / "assets", out / "assets", dirs_exist_ok=True)
    data = json.dumps(dict(year=YEAR, today=o.today, preview=o.preview, jams=jams), ensure_ascii=False,
                      separators=(",", ":")).replace("<", "\\u003c")
    page = (HERE / "player.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(page.replace("/*DATA*/null", data), encoding="utf-8")
    print(f"{len(jams)} jams built")
    # The site still goes out when one file is wrong; the workflow reports these afterwards.
    Path(HERE / "problems.txt").write_text("\n".join(problems), encoding="utf-8")
    for p in problems:
        print(f"::error::{p}")


if __name__ == "__main__":
    main()

"""
Orion 1.2 add-ons that need no retraining:
  - long-term memory    (/remember, /forget, /memories)
  - /analyze            any CSV or Excel file you attach (pandas does the math)
  - vision helpers      (attach a photo; needs models/vision/*.gguf)
  - voice               (speech-to-text with faster-whisper, text-to-speech with Piper)
  - /imagine            image generation with stable-diffusion.cpp
Every feature is optional: if its files aren't installed, Orion explains what's missing.
"""
import base64
import glob
import io
import json
import os
import re
import subprocess
import tempfile
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(HERE, "data", "long_term_memory.json")
VISION_DIR = os.path.join(HERE, "models", "vision")
VOICE_DIR = os.environ.get("ORION_VOICE_DIR", os.path.join(HERE, "voice"))
SD_DIR = os.environ.get("ORION_IMAGE_DIR", os.path.join(HERE, "imagine"))
OUTPUT_DIR = os.path.join(HERE, "outputs")


# ======================================================================= long-term memory
def load_memories():
    try:
        with open(MEMORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save(mem):
    os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=1, ensure_ascii=False)


def add_memory(fact):
    fact = fact.strip()
    if not fact:
        return "Tell me what to remember, like `/remember my brother's name is Darius`."
    mem = load_memories()
    if fact.lower() not in (m.lower() for m in mem):
        mem.append(fact)
        _save(mem)
    return f"Got it, I'll remember: *{fact}*"


def forget_memory(text):
    mem = load_memories()
    text = text.strip()
    if text.lower() == "all":
        _save([])
        return "I've forgotten everything in my long-term memory."
    if text.isdigit() and 1 <= int(text) <= len(mem):
        gone = mem.pop(int(text) - 1)
    else:
        hits = [m for m in mem if text.lower() in m.lower()]
        if not text or not hits:
            return "I couldn't find that. Type `/memories` to see the list, then `/forget 2` (by number)."
        gone = hits[0]
        mem.remove(gone)
    _save(mem)
    return f"Forgotten: *{gone}*"


def list_memories():
    mem = load_memories()
    if not mem:
        return "My long-term memory is empty. Add something with `/remember ...`."
    return "**What I remember about you:**\n" + "\n".join(f"{i}. {m}" for i, m in enumerate(mem, 1))


def memory_prompt():
    mem = load_memories()
    if not mem:
        return ""
    return "\n\nThings the user asked you to remember (use them when relevant):\n" + "\n".join(f"- {m}" for m in mem)


# ======================================================================= /analyze (pandas does the math)
TREND_WORDS = ["trend", "over time", "month", "monthly", "week", "grow", "increase", "decrease", "change", "rising", "falling", "forecast", "predict"]


def _fmt(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if v.is_integer():
        return f"{int(v):,}"
    return f"{v:,.2f}"


def _load_table(path):
    import pandas as pd
    if path.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    is_text = lambda col: pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])
    for c in df.columns:                                   # detect date columns
        if is_text(c) and (re.search(r"date|time|day|month|week|year", c, re.I) or c.lower() == "when"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(df[c], errors="coerce")
            if parsed.notna().mean() > 0.8:
                df[c] = parsed
    for c in df.columns:                                   # numbers stored as text ("1,234")
        if is_text(c):
            num = pd.to_numeric(df[c].astype(str).str.replace(",", "").str.strip(), errors="coerce")
            if num.notna().mean() > 0.9:
                df[c] = num
    return df


def analyze_table(path, question):
    """Returns (data_block, status). Every number here is computed by pandas."""
    import numpy as np
    import pandas as pd
    try:
        df = _load_table(path)
    except Exception as e:
        return f"[DATA] Couldn't read the file: {e}", "Couldn't read the file"
    name = os.path.basename(path)
    q = question.lower()
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in num_cols and c not in date_cols]
    mentioned = [c for c in df.columns if c.lower() in q or c.lower().replace("_", " ") in q]
    target = next((c for c in mentioned if c in num_cols), num_cols[0] if num_cols else None)
    m = re.search(r"\b(?:by|per|each|which)\s+([a-z0-9_ ]+)", q)
    group = next((c for c in mentioned if c in cat_cols), None)
    if group is None and m:
        word = m.group(1).split()[0]
        group = next((c for c in cat_cols if word in c.lower() or c.lower() in word), None)

    lines = [f"File: {name}, {len(df):,} rows, columns: " + ", ".join(
        f"{c} ({'number' if c in num_cols else 'date' if c in date_cols else 'text'})" for c in df.columns)]
    status = f"Analyzed {name} with pandas"

    if date_cols and target and any(w in q for w in TREND_WORDS):
        d = date_cols[0]
        s = df.set_index(d)[target].resample("MS").sum().dropna()
        if len(s) >= 2:
            x = np.arange(len(s))
            slope = np.polyfit(x, s.values.astype(float), 1)[0]
            ch = (s.iloc[-1] - s.iloc[0]) / s.iloc[0] * 100 if s.iloc[0] else float("nan")
            lines += [f"Monthly total of {target} ({s.index[0]:%b %Y} to {s.index[-1]:%b %Y}): " +
                      ", ".join(f"{k:%b %Y} {_fmt(v)}" for k, v in s.tail(24).items()),
                      f"Change first to last month: {_fmt(s.iloc[-1] - s.iloc[0])} ({ch:+.1f}%)",
                      f"Trend line: {'rising' if slope > 0 else 'falling'} by about {_fmt(abs(slope))} per month",
                      f"Highest month: {s.idxmax():%b %Y} ({_fmt(s.max())}); lowest month: {s.idxmin():%b %Y} ({_fmt(s.min())})"]
            status = f"Found the monthly trend in {name}"
    elif group and target:
        g = df.groupby(group)[target].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False)
        lines += [f"{target} by {group} (total, average, rows), highest first: " +
                  "; ".join(f"{k}: {_fmt(r['sum'])}, avg {_fmt(r['mean'])}, n={int(r['count'])}" for k, r in g.head(12).iterrows()),
                  f"Highest total: {g.index[0]} ({_fmt(g['sum'].iloc[0])}); lowest total: {g.index[-1]} ({_fmt(g['sum'].iloc[-1])})"]
        status = f"Grouped {target} by {group} in {name}"
    elif group:
        vc = df[group].value_counts().head(12)
        lines.append(f"Most common {group}: " + ", ".join(f"{k} ({v})" for k, v in vc.items()))
    else:
        for c in (mentioned if mentioned else num_cols)[:6]:
            if c in num_cols:
                s = df[c].dropna()
                lines.append(f"{c}: total {_fmt(s.sum())}, average {_fmt(s.mean())}, median {_fmt(s.median())}, "
                             f"min {_fmt(s.min())}, max {_fmt(s.max())}")
        for c in cat_cols[:2]:
            vc = df[c].value_counts().head(5)
            lines.append(f"Most common {c}: " + ", ".join(f"{k} ({v})" for k, v in vc.items()))
        if date_cols:
            d = df[date_cols[0]].dropna()
            lines.append(f"Dates in {date_cols[0]}: {d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}")
    block = "[DATA computed by Python, exact. Source: " + name + "]\n" + "\n".join(f"- {l}" for l in lines)
    return block[:3500], status


DATA_EXT = (".csv", ".xlsx", ".xls", ".tsv")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")


# ======================================================================= vision
def vision_available():
    return bool(glob.glob(os.path.join(VISION_DIR, "*.gguf")))


def image_data_url(path, max_side=768):
    """Shrink the photo first: smaller images are much faster for the vision model on a CPU."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ======================================================================= voice
_stt = None
_tts = None


def stt_available():
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def transcribe(audio_path):
    global _stt
    from faster_whisper import WhisperModel
    if _stt is None:
        _stt = WhisperModel("base.en", device="cpu", compute_type="int8",
                            download_root=os.path.join(HERE, "voice", "whisper"))
    segments, _ = _stt.transcribe(audio_path, beam_size=1, vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()


def tts_voice_file():
    v = sorted(glob.glob(os.path.join(VOICE_DIR, "*.onnx")))
    return v[0] if v else None


def speak(text):
    """Returns a .wav path, or None if Piper or a voice file is missing."""
    global _tts
    path = tts_voice_file()
    if not path:
        return None
    try:
        from piper_tts import PiperVoice
    except ImportError:
        try:
            from piper import PiperVoice
        except ImportError:
            return None
    if _tts is None:
        _tts = PiperVoice.load(path)
    clean = re.sub(r"[*_`#>|]", "", text)                  # don't read markdown symbols out loud
    clean = re.sub(r"\[.*?\]\(.*?\)", "", clean)[:1500]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, f"reply_{int(time.time() * 1000)}.wav")
    with wave.open(out, "wb") as wf:
        _tts.synthesize_wav(clean, wf)
    return out


# ======================================================================= /imagine (stable-diffusion.cpp)
def _sd_exe():
    for name in ("sd-cli.exe", "sd.exe", "sd-cli", "sd"):
        hits = glob.glob(os.path.join(SD_DIR, "**", name), recursive=True)
        if hits:
            return hits[0]
    return None


def _sd_model():
    hits = [p for p in glob.glob(os.path.join(SD_DIR, "**", "*.*"), recursive=True)
            if p.lower().endswith((".safetensors", ".gguf", ".ckpt"))]
    return max(hits, key=os.path.getsize) if hits else None


def imagine_ready():
    exe, model = _sd_exe(), _sd_model()
    if not exe:
        return False, "Image generation isn't installed yet: put the stable-diffusion.cpp Windows files in the `imagine` folder."
    if not model:
        return False, "No image model found: put `sd_turbo.safetensors` in the `imagine` folder."
    return True, ""


def generate_image(prompt, size=512, steps=1, timeout=900):
    """Runs sd-cli once. SD-Turbo makes a decent 512x512 image in a single step."""
    ok, why = imagine_ready()
    if not ok:
        raise RuntimeError(why)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = os.path.join(OUTPUT_DIR, f"image_{int(time.time())}.png")
    cmd = [_sd_exe(), "--model", _sd_model(), "--prompt", prompt, "--width", str(size), "--height", str(size),
           "--steps", str(steps), "--cfg-scale", "1.0", "--seed", "-1", "--threads", str(os.cpu_count() or 4),
           "--output", out]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0 or not os.path.exists(out):
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
        raise RuntimeError("Image generation failed: " + " | ".join(tail))
    return out

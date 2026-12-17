"""Own and manage only Orion's llama.cpp child process; never kill other services."""
from __future__ import annotations
import atexit
import os
import subprocess
import threading
import time
from pathlib import Path
import requests
import psutil

ROOT = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("ORION_MODEL_DIR", ROOT / "models"))
LLAMA = Path(os.environ.get("ORION_LLAMA_DIR", ROOT / "llama"))
PORT = int(os.environ.get("ORION_ENGINE_PORT", "8081"))
SERVER = f"http://127.0.0.1:{PORT}"
MODES = {"Fast": (False, 384), "Balanced": (False, 1200), "Deep": (True, 2500)}

def select_mode(text, preference="Auto"):
    if preference in MODES:
        return preference
    low = text.casefold()
    if any(x in low for x in ("prove", "derive", "debug", "step by step", "compare approaches", "complex", "design a system")) or len(text) > 600:
        return "Deep"
    if len(text) < 65 and not any(x in low for x in ("explain", "summarize", "analyse", "analyze", "research")):
        return "Fast"
    return "Balanced"

def list_models():
    return sorted(p.name for p in MODELS.glob("*.gguf") if p.is_file() and p.resolve().parent == MODELS.resolve())

def resolve_model(name):
    if name not in list_models():
        raise ValueError("Choose a GGUF file from the model directory.")
    return (MODELS / name).resolve()

def health():
    try:
        return requests.get(SERVER + "/health", timeout=1).status_code == 200
    except requests.RequestException:
        return False

class Engine:
    def __init__(self):
        self.process = None
        self.name = None
        self.lock = threading.RLock()
        self.load_seconds = None
        self.projector = None

    def stop(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            self.process = None
            self.name = None

    def load(self, name, timeout=120, projector=None):
        with self.lock:
            model = resolve_model(name)
            if self.name == name and self.projector == projector and self.process and self.process.poll() is None and health():
                return
            self.stop()
            if health():
                raise RuntimeError("Another service uses Orion's engine port. Set ORION_ENGINE_PORT to a free port.")
            executable = LLAMA / ("llama-server.exe" if os.name == "nt" else "llama-server")
            if not executable.is_file():
                raise FileNotFoundError("Install llama.cpp in the llama directory or set ORION_LLAMA_DIR.")
            mode = [str(executable.resolve()), "-m", str(model), "--host", "127.0.0.1", "--port", str(PORT),
                    "-c", "8192", "-t", str(max(1, min(4, os.cpu_count() or 1))), "--jinja"]
            if projector:
                vision_root = (MODELS / "vision").resolve()
                resolved = (vision_root / projector).resolve()
                if resolved.parent != vision_root or not resolved.is_file() or resolved.suffix.lower() != ".gguf":
                    raise ValueError("Select a compatible projector in models/vision.")
                mode += ["--mmproj", str(resolved)]
            log = ROOT / "data" / "engine.log"
            log.parent.mkdir(exist_ok=True)
            start = time.monotonic()
            with log.open("w", encoding="utf-8") as out:
                self.process = subprocess.Popen(mode, cwd=str(LLAMA), stdout=out, stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                while time.monotonic() - start < timeout:
                    if self.process.poll() is not None:
                        raise RuntimeError("Model engine exited. See data/engine.log for details.")
                    if health():
                        self.name = name
                        self.projector = projector
                        self.load_seconds = time.monotonic() - start
                        return
                    time.sleep(0.5)
                raise TimeoutError("Model did not start within the time limit. See data/engine.log.")
            except BaseException:
                self.stop()
                raise

    def status(self):
        ram = psutil.virtual_memory()
        name = self.name or "No model loaded"
        cpu = psutil.cpu_percent(interval=None)
        memory = f"{ram.used/2**30:.1f}/{ram.total/2**30:.1f} GiB"
        load = f" | load {self.load_seconds:.1f}s" if self.name and self.load_seconds is not None else ""
        return f"**{name}** | CPU {cpu:.0f}% | RAM {memory}{load}"

ENGINE = Engine()
atexit.register(ENGINE.stop)

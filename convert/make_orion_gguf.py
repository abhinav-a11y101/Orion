"""
Turns your trained Orion 1.2 add-on (orion-1.2-lora) into the model file the app runs:
    models/orion-1.2-Q4_K_M.gguf
No training and no GPU needed. Run it with make_orion_gguf.bat.

What it does (each step is skipped if it already finished, so you can re-run after a crash):
  1. Downloads the base model Qwen3.5-4B (about 9 GB, needs internet)
  2. Merges your add-on into it (needs about 10 GB of free RAM - close other apps)
  3. Converts the merged model to GGUF with llama.cpp's converter
  4. Compresses it to 4-bit (Q4_K_M, about 2.5-3 GB) with llama-quantize
"""
import gc
import glob
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
BASE_ID = "unsloth/Qwen3.5-4B"                      # the exact base the add-on was trained on
LORA = os.path.join(HERE, "orion-1.2-lora")
WORK = os.path.join(HERE, "work")
BASE_DIR = os.path.join(WORK, "base")
MERGED = os.path.join(WORK, "merged")
BF16 = os.path.join(WORK, "orion-1.2-bf16.gguf")
QUANT = os.path.join(APP, "llama", "llama-quantize.exe" if os.name == "nt" else "llama-quantize")
OUT = os.path.join(APP, "models", "orion-1.2-Q4_K_M.gguf")
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]


def step(n, text):
    print(f"\n=== Step {n}/4: {text} ===", flush=True)


def stop(msg):
    print("\n[!] " + msg)
    sys.exit(1)


def find_converter():
    hits = glob.glob(os.path.join(HERE, "**", "convert_hf_to_gguf.py"), recursive=True)
    if not hits:
        stop("Can't find convert_hf_to_gguf.py. Unzip the llama.cpp *source code* zip into the convert folder.")
    return hits[0]


# ---------------------------------------------------------------- checks
if not os.path.exists(os.path.join(LORA, "adapter_config.json")):
    stop(f"Can't find {LORA}\\adapter_config.json. Unzip orion-1_2-lora.zip into a folder named orion-1.2-lora inside the convert folder.")
if not os.path.exists(QUANT):
    stop(f"Can't find {QUANT}. Unzip the llama.cpp Windows (bin-win-cpu-x64) download into the llama folder first.")
CONVERTER = find_converter()
free_gb = shutil.disk_usage(HERE).free / 1e9
if free_gb < 30 and not os.path.exists(BF16):
    stop(f"Only {free_gb:.0f} GB free on this drive; this needs about 30 GB while it works.")
if os.path.exists(OUT):
    print(f"{OUT} already exists. Delete it if you want to rebuild it.")
    sys.exit(0)
os.makedirs(WORK, exist_ok=True)
t_all = time.time()

# ---------------------------------------------------------------- 1. download base
step(1, f"Download {BASE_ID} (about 9 GB, one time)")
if os.environ.get("ORION_SKIP_DOWNLOAD"):               # testing only
    print("Skipped (test mode).")
elif not os.path.exists(MERGED) and not os.path.exists(BF16):
    from huggingface_hub import snapshot_download
    snapshot_download(BASE_ID, local_dir=BASE_DIR,
                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"])
else:
    print("Already done, skipping.")

# ---------------------------------------------------------------- 2. merge
step(2, "Merge your Orion training into the model (5-15 min, uses ~10 GB RAM)")
if not os.path.exists(os.path.join(MERGED, "config.json")) and not os.path.exists(BF16):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(os.cpu_count() or 4)
    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(BASE_DIR, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    print("Applying Orion add-on and merging...")
    model = PeftModel.from_pretrained(model, LORA).merge_and_unload()
    print("Saving merged model...")
    model.save_pretrained(MERGED, max_shard_size="2GB")
    for f in TOKENIZER_FILES:                          # the tokenizer + chat template used in training
        if os.path.exists(os.path.join(LORA, f)):
            shutil.copy(os.path.join(LORA, f), MERGED)
    del model
    gc.collect()
else:
    print("Already done, skipping.")

# ---------------------------------------------------------------- 3. convert
step(3, "Convert to GGUF (5-15 min)")
if not os.path.exists(BF16):
    r = subprocess.run([sys.executable, CONVERTER, MERGED, "--no-mtp", "--outtype", "bf16", "--outfile", BF16])
    if r.returncode != 0 or not os.path.exists(BF16):
        stop("Conversion failed - copy the error above and send it for help.")
else:
    print("Already done, skipping.")

# ---------------------------------------------------------------- 4. quantize
step(4, "Compress to 4-bit Q4_K_M (5-10 min)")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
r = subprocess.run([QUANT, BF16, OUT, "Q4_K_M"])
if r.returncode != 0 or not os.path.exists(OUT):
    stop("Compression failed - copy the error above and send it for help.")

print(f"\nDONE in {(time.time() - t_all) / 60:.0f} minutes!")
print(f"Orion 1.2 is ready: {OUT} ({os.path.getsize(OUT) / 1e9:.1f} GB)")
print(f"You can now delete the folder {WORK} to free about 25 GB (it only holds temporary files).")
print("Start Orion with start_orion.bat.")

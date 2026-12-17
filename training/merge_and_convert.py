"""Optional local-only merge and quantisation. Use only after adapter review."""
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",type=Path,required=True,help="Reviewed local base model")
    ap.add_argument("--adapter",type=Path,required=True,help="Reviewed local LoRA adapter")
    ap.add_argument("--llama-source",type=Path,required=True)
    ap.add_argument("--quantizer",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--reviewed",action="store_true",help="Confirm privacy, licensing and model evaluation reviewed")
    args=ap.parse_args()
    if not args.reviewed:
        raise SystemExit("Review the adapter, data and evaluation before merging.")
    for folder in (args.base,args.adapter,args.llama_source):
        if not folder.is_dir():raise SystemExit(f"Missing directory: {folder}")
    if not args.quantizer.is_file():raise SystemExit("Missing llama-quantize binary.")
    converter=args.llama_source/"convert_hf_to_gguf.py"
    if not converter.is_file():raise SystemExit("Missing llama.cpp converter.")
    args.out.mkdir(parents=True,exist_ok=True)
    merged=args.out/"merged"
    bf16=args.out/"orion-1.3-bf16.gguf"
    quantized=args.out/"orion-1.3-Q4_K_M.gguf"
    if merged.exists() or bf16.exists() or quantized.exists():
        raise SystemExit("Choose an empty output location; existing models are not overwritten.")
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from peft import PeftModel
    tokenizer=AutoTokenizer.from_pretrained(args.adapter,local_files_only=True,trust_remote_code=False)
    base=AutoModelForCausalLM.from_pretrained(args.base,torch_dtype=torch.bfloat16,local_files_only=True,trust_remote_code=False)
    model=PeftModel.from_pretrained(base,args.adapter,local_files_only=True).merge_and_unload()
    model.save_pretrained(merged,safe_serialization=True)
    tokenizer.save_pretrained(merged)
    del model,base
    subprocess.run([sys.executable,str(converter),str(merged),"--outtype","bf16","--outfile",str(bf16)],check=True)
    subprocess.run([str(args.quantizer.resolve()),str(bf16),str(quantized),"Q4_K_M"],check=True)
    print("Local GGUF created:",quantized)
if __name__=="__main__":main()

"""GPU-only experimental LoRA pipeline. No remote uploads; local model path required."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base",required=True,type=Path,help="Local, licensed Qwen3.5-4B model directory")
    ap.add_argument("--data",type=Path,default=Path(__file__).parent/"generated")
    ap.add_argument("--out",type=Path,default=Path(__file__).parent/"artifacts"/"adapter")
    ap.add_argument("--steps",type=int,default=100)
    ap.add_argument("--max-length",type=int,default=512)
    args=ap.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not detected. Training was not started.")
    if not args.base.is_dir():
        raise SystemExit("Supply a reviewed local base-model directory.")
    from transformers import AutoTokenizer,AutoModelForCausalLM,Trainer,TrainingArguments
    from peft import LoraConfig,get_peft_model
    tokenizer=AutoTokenizer.from_pretrained(args.base,local_files_only=True,trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=AutoModelForCausalLM.from_pretrained(args.base,torch_dtype=dtype,local_files_only=True,trust_remote_code=False)
    model.config.use_cache=False
    model=get_peft_model(model,LoraConfig(r=16,lora_alpha=16,lora_dropout=.05,target_modules=["q_proj","k_proj","v_proj","o_proj"],task_type="CAUSAL_LM"))
    def load(path):
        result=[]
        for line in path.read_text(encoding="utf-8").splitlines():
            messages=json.loads(line)["messages"]
            prompt=tokenizer.apply_chat_template(messages[:-1],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            full=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,enable_thinking=False)
            prefix=tokenizer(prompt,add_special_tokens=False)["input_ids"]
            tokens=tokenizer(full,add_special_tokens=False)["input_ids"]
            if tokens[:len(prefix)]!=prefix:
                continue
            if len(tokens)>args.max_length or len(prefix)>=len(tokens):
                continue
            result.append({"input_ids":tokens,"attention_mask":[1]*len(tokens),"labels":[-100]*len(prefix)+tokens[len(prefix):]})
        if not result:
            raise ValueError(f"No valid samples in {path}")
        return result
    def collate(batch):
        maximum=max(len(row["input_ids"]) for row in batch)
        return {key:torch.tensor([row[key]+[padding]*(maximum-len(row[key])) for row in batch]) for key,padding in
                (("input_ids",tokenizer.pad_token_id),("attention_mask",0),("labels",-100))}
    train=load(args.data/"train.jsonl");val=load(args.data/"validation.jsonl")
    config=TrainingArguments(output_dir=str(args.out),max_steps=args.steps,per_device_train_batch_size=1,
            gradient_accumulation_steps=8,gradient_checkpointing=True,learning_rate=2e-5,
            bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,eval_strategy="steps",eval_steps=25,
            save_strategy="steps",save_steps=25,save_total_limit=2,logging_steps=10,report_to="none",seed=130)
    trainer=Trainer(model=model,args=config,train_dataset=train,eval_dataset=val,data_collator=collate,processing_class=tokenizer)
    trainer.train()
    trainer.save_model(str(args.out))
    tokenizer.save_pretrained(args.out)
    print("Experimental adapter saved locally. Evaluate quality, privacy and safety before distribution.")
if __name__=="__main__":main()

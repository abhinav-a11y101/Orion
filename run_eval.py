"""Run the same prompts against locally available GGUF models; manual grading, no uploads."""
import argparse,csv,time
from pathlib import Path
from orion_engine import ENGINE,list_models
import orion_core as core

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--models",nargs="+",choices=list_models(),help="Model filenames to compare; defaults to all installed models")
    ap.add_argument("--think",action="store_true")
    ap.add_argument("--limit",type=int,default=0)
    ap.add_argument("--out",type=Path,default=Path(__file__).parent/"data"/"evaluation.csv")
    args=ap.parse_args()
    models=args.models or list_models()
    if not models:
        raise SystemExit("Install compatible GGUF files before evaluating.")
    questions=[line.strip().split("|",2) for line in (Path(__file__).parent/"eval_questions.txt").read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    if args.limit:
        questions=questions[:args.limit]
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("w",encoding="utf-8",newline="") as result:
        writer=csv.writer(result)
        writer.writerow(["model","mode","category","prompt","expected characteristics","response","seconds","human score (0-2)"])
        try:
            for name in models:
                ENGINE.load(name)
                for category,prompt,expected in questions:
                    start=time.monotonic()
                    system="You are a helpful, accurate assistant. Admit uncertainty."
                    response="".join(piece for kind,piece in core.stream_reply(system,[],prompt,args.think,max_tokens=600) if kind=="answer")
                    writer.writerow([name,"Deep" if args.think else "Balanced",category,prompt,expected,response,round(time.monotonic()-start,2),""])
                    result.flush()
        finally:
            ENGINE.stop()
    print("Saved local manual evaluation:",args.out)
if __name__=="__main__":main()

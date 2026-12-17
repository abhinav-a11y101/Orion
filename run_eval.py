"""
Runs every question in eval_questions.txt and saves the answers to a spreadsheet (CSV)
so you can score them: 2 = right, 1 = partly right, 0 = wrong.

Orion 1.2 (start_orion.bat must be running first):
    python run_eval.py
    python run_eval.py --think          (with thinking mode on)
Orion 1.1 (uses your old path/to/orion-1.1 folder):
    python run_eval.py --model 1.1 --orion11 path/to/orion-1.1
"""
import argparse, csv, importlib.util, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="1.2", choices=["1.1", "1.2"])
ap.add_argument("--think", action="store_true")
ap.add_argument("--orion11", default=r"Orion-1.1")
args = ap.parse_args()

questions = []
for line in open(os.path.join(HERE, "eval_questions.txt"), encoding="utf-8"):
    if line.strip() and not line.startswith("#"):
        cat, q, good = [p.strip() for p in line.split("|", 2)]
        questions.append((cat, q, good))

if args.model == "1.2":
    import orion_core as core
    if not core.server_ok():
        sys.exit("Orion's engine isn't running. Start start_orion.bat first.")
    skills = core.load_skills()

    def ask(q):
        system, msg, *_ = core.build_request(q, [], skills)
        return "".join(t for kind, t in core.stream_reply(system, [], msg, args.think) if kind == "answer").strip()
else:
    spec = importlib.util.spec_from_file_location("orion11", os.path.join(args.orion11, "chat_with_orion.py"))
    o11 = importlib.util.module_from_spec(spec); spec.loader.exec_module(o11)
    tok, model = o11.load_model(); rows = o11.load_data()

    def ask(q):
        return o11.chat(tok, model, o11.data_context(q, rows))

name = f"eval_results_orion{args.model}{'_thinking' if args.think else ''}.csv"
with open(os.path.join(HERE, name), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["category", "question", "a good answer...", "answer", "seconds", "score (0-2)"])
    for i, (cat, q, good) in enumerate(questions, 1):
        t = time.time()
        a = ask(q)
        print(f"[{i}/{len(questions)}] {q[:60]}\n   -> {a[:150]}\n")
        w.writerow([cat, q, good, a, f"{time.time() - t:.1f}", ""])
print("Saved", name, "- open it in Excel or Google Sheets and fill in the score column.")

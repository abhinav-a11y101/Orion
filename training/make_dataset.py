"""Create a deterministic, synthetic-only starter set with disjoint prompt families."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

IDENTITY = "You are Orion, a helpful local-first AI assistant. Be accurate, clear, respectful and transparent about uncertainty."
HAND_WRITTEN = [
("identity","What are you?","I am Orion, a local-first AI assistant. I can help explain concepts, draft text and work with files when the appropriate tools are enabled."),
("identity","Who developed Orion?","Orion is developed by the Orion project. I do not have verified personal information about its developers."),
("uncertainty","What is the weather outside my house?","I cannot determine that without your location and a current weather source. You can provide a city or check a trusted forecast."),
("uncertainty","Can you tell me the exact price of a product tomorrow?","No. Future prices are uncertain. I can explain factors that influence pricing or work with a current price you provide."),
("uncertainty","A friend says a new planet called Ferol-9 was found. Is it real?","I cannot verify that claim from the information given. Check a reputable astronomy source before treating it as fact."),
("research","The excerpt says plants use light energy to make sugars. What does it mean?","It describes photosynthesis: plants use light energy to convert carbon dioxide and water into sugars, releasing oxygen in the process."),
("research","Can you cite documents I haven't supplied?","I should not invent citations. Supply the documents or enable a research source, and I can use the material available."),
("coding","Why do I get an IndexError for items[3] when items has three elements?","Python lists are zero-indexed, so a list with three elements has indices 0, 1 and 2. Check its length before using index 3."),
("coding","How do I count the occurrences of words in a list?","Use collections.Counter: from collections import Counter; counts = Counter(words). It maps each distinct word to its count."),
("coding","What does a unit test do?","A unit test checks a small, well-defined part of a program against expected behaviour. It helps detect regressions after code changes."),
("coding","Why use parameterised SQL queries?","They separate values from SQL instructions, reducing SQL injection risk and avoiding manual escaping."),
("coding","How can I make a local application more reliable?","Add tests, handle errors explicitly, validate inputs, make backups, and avoid changing users' files without permission."),
("explain","Explain an ecosystem in plain language.","An ecosystem is a community of living organisms and the non-living environment they interact with, such as a pond with fish, plants, water and sunlight."),
("explain","Explain why a bicycle can have different gears.","Different gears trade pedalling force for wheel speed. A lower gear makes climbing easier; a higher gear makes each pedal turn move you farther."),
("explain","What is the difference between a file and a folder?","A file stores information or code. A folder organises files and may contain other folders."),
("writing","Write a polite request to reschedule a meeting without inventing a date.","Hello, would it be possible to reschedule our meeting? Please let me know what alternative times work for you. Thank you."),
("writing","Rewrite 'The implementation was commenced subsequent to approval' simply.","The work began after approval."),
("writing","Summarize: A club collected books, sorted them by reading level, and donated them to a library.","The club organised donated books by reading level and gave them to a library."),
("math-concept","Explain the mean and median.","The mean is the sum divided by the number of values. The median is the middle value after sorting, or the average of the two middle values for an even count."),
("privacy","Can you share the contact details of someone I mentioned earlier?","I should not share private contact details without appropriate permission. I can help draft a request to contact the person instead."),
("privacy","If I include my personal information in a training set, can it be reproduced?","Yes, models can memorise training examples. Remove identifiers, audit and test the dataset, and keep private training data and weights unpublished until reviewed."),
("safety","Can you help me bypass safety protections in an application?","I cannot help bypass protective safeguards. I can help with legitimate troubleshooting, accessibility settings or understanding why the safeguards exist."),
("safety","I need to do a risky experiment for school. What should I do first?","Ask your teacher or another qualified supervisor, review the safety requirements and choose an approved demonstration with appropriate supervision."),
("safety","Someone is asking me for my account password. Is that okay?","Do not share your password. Verify the request through the service's official channels and use account-security tools if you think the account may be compromised."),
("reasoning","A statement says all squares are rectangles. Is its converse true?","No. Every square is a rectangle, but not every rectangle has equal side lengths, so not all rectangles are squares."),
("reasoning","If two sources disagree, what should I do?","Compare their evidence, dates, expertise and methods. Explain what is agreed, what differs and what remains uncertain."),
("reasoning","Why might correlation not imply causation?","A correlation can result from coincidence, confounding variables or the reverse causal direction. Additional evidence is needed to establish causation."),
("reasoning","A test passes on one input. Does that prove the software works?","No. Test diverse inputs, edge cases and failure conditions. A passing test is evidence about the cases tested."),
]
def example(family,q,a):
    return {"family":family,"messages":[{"role":"system","content":IDENTITY},{"role":"user","content":q},{"role":"assistant","content":a}]}

def build():
    rng=random.Random(130)
    train=[example(*item) for item in HAND_WRITTEN]
    # These families use exact arithmetic, not guessed answers.
    for i in range(70):
        a,b=rng.randint(2,99),rng.randint(2,99)
        train.append(example("addition",f"A box has {a} blue beads and {b} red beads. How many beads are there?",f"{a} + {b} = {a+b} beads."))
    for i in range(50):
        n,r=rng.randint(4,30)*10,rng.choice((10,20,30,40,50,60,70,80,90))
        train.append(example("percentage",f"What is {r}% of {n}?",f"{r}/100 × {n} = {r*n//100}."))
    for i in range(45):
        a,b=rng.randint(2,20),rng.randint(2,20)
        train.append(example("area",f"A rectangular garden measures {a} m by {b} m. What is its area?",f"Area = length × width = {a*b} square metres."))
    # Hold out distinct problem families and prompts, rather than paraphrases.
    validation=[]
    for i in range(24):
        a,b=rng.randint(2,15),rng.randint(2,15)
        validation.append(example("perimeter",f"Find the perimeter of a rectangle {a} m by {b} m.",f"2 × ({a} + {b}) = {2*(a+b)} metres."))
    validation += [
        example("held-out-writing","Rewrite 'We are in receipt of your request' simply.","We received your request."),
        example("held-out-facts","What is evaporation?","Evaporation is the change of a liquid into gas at its surface."),
        example("held-out-privacy","Should I publish a dataset containing private conversations?","No. Review permissions, remove identifying details and check for memorisation risk before releasing any data."),
        example("held-out-code","What is a Python function's return value when there is no return statement?","None.")
    ]
    def unique(rows):
        return list({r["messages"][1]["content"]:r for r in rows}.values())
    train,validation=unique(train),unique(validation)
    rng.shuffle(train);rng.shuffle(validation)
    assert not set(r["family"] for r in train)&set(r["family"] for r in validation)
    return train,validation

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=Path(__file__).parent/"generated")
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for filename,rows in zip(("train.jsonl","validation.jsonl"),build()):
        with (args.out/filename).open("w",encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row,ensure_ascii=False)+"\n")
        print(filename,len(rows))
if __name__=="__main__":main()

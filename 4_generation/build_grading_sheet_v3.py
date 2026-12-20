#!/usr/bin/env python3
"""
build_grading_sheet_v3.py -- one Excel sheet for grading generator answers (stage 1 or stage 2), side by side and blind.

  python build_grading_sheet_v3.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl \
      --run qwen_full=gen_s2_qwen_full.jsonl --run eurollm_full=gen_s2_eurollm_full.jsonl --out grading_stage2.xlsx

One row per question: question, gold section, the text that was handed to the models, whether a correct section was among
it, and every model's answer as "Answer A", "Answer B" ... in a random order per question (fixed seed). The key is on the
sheet "key" (delete that sheet in the copies for the graders). All runs in one sheet must have been given the SAME text
(the script stops otherwise). Answers are read again from the raw model output, so repaired JSON is shown and cut-off or
broken output is marked. Grades: correct / partly / wrong, plus an omission flag (yes/no: did the answer leave out a warning,
a prohibition or one branch of a conditional procedure?), one pair of columns per person and answer. If the correct section
is NOT in the text handed over, judge the answer only against that text (a retrieval problem is not the generator's fault),
and write it in the comment.
"""
import argparse, json, random, sys
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter as L
import generate_answers_v6 as G

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True); ap.add_argument("--questions", required=True)
    ap.add_argument("--run", action="append", required=True, help="name=path of a gen_*.jsonl file (repeat for each model)")
    ap.add_argument("--out", default="grading.xlsx"); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--split", default="dev"); ap.add_argument("--max-words", type=int, default=1500)
    a = ap.parse_args()
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    qs = [q for q in map(json.loads, open(a.questions, encoding="utf-8")) if q["split"] == a.split]
    runs = {}
    for spec in a.run:
        name, path = spec.split("=", 1)
        runs[name] = {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8"))}
    names = list(runs); letters = "ABCDEFGH"[:len(names)]
    rnd = random.Random(a.seed)
    wb = Workbook(); ws = wb.active; ws.title = "grading"; key = wb.create_sheet("key")
    head = ["id", "question", "gold section", "correct section in the text?", "text handed to the models"]
    for X in letters: head += [f"Answer {X}", f"Sources {X}"]
    for X in letters: head += [f"verdict {X} (person 1)", f"omission {X} (person 1)", f"verdict {X} (person 2)", f"omission {X} (person 2)"]
    head += ["comment"]
    ws.append(head); key.append(["id"] + [f"Answer {X} is" for X in letters])
    for c in ws[1]: c.font = Font(bold=True); c.alignment = Alignment(wrap_text=True, vertical="top")
    for q in qs:
        ctx = {}
        for n in names:
            r = runs[n].get(q["id"])
            if r is None: sys.exit(f"{n} has no answer for {q['id']}")
            if "context" in r: ctx[n] = (r["context"], r.get("gold_in_context"))
            else:                                             # older stage-1 runs: rebuild the text of the gold sections
                sel, _ = G.gold_chunks(chunks, q, a.max_words); ctx[n] = (G.render(sel), 1)
        if len({c[0] for c in ctx.values()}) != 1: sys.exit(f"{q['id']}: the runs were given DIFFERENT text; they cannot be graded side by side")
        text, gold_in = next(iter(ctx.values()))
        order = names[:]; rnd.shuffle(order)
        row = [q["id"], q["question"], q["gold_raw"], "yes" if gold_in else "NO", text[:30000]]
        for n in order:
            r = runs[n][q["id"]]
            d, strict = G.parse_answer(r["raw"])
            if d is None: ans, src = "[UNUSABLE: broken or cut-off JSON. Raw text:] " + r["raw"][:3000], ""
            else:
                src = " ; ".join(dict.fromkeys(str(x).strip() for x in d["kilder"]))
                ans = d["svar"].strip() if d["fundet"] is True else "[model says: not found]"
                if d["fundet"] is True and not strict: ans += "\n[format of the JSON was repaired; content unchanged]"
            row += [ans, src]
        row += [""] * (4 * len(letters) + 1)
        ws.append(row); key.append([q["id"]] + order)
    widths = {1: 6, 2: 34, 3: 11, 4: 12, 5: 70}; col = 6
    for _ in letters: widths[col] = 48; widths[col + 1] = 24; col += 2
    for _ in letters: widths.update({col: 12, col + 1: 11, col + 2: 12, col + 3: 11}); col += 4
    widths[col] = 40
    for k, v in widths.items(): ws.column_dimensions[L(k)].width = v
    for row in ws.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[row[0].row].height = 230
    first_grade = 6 + 2 * len(letters)
    dv1 = DataValidation(type="list", formula1='"correct,partly,wrong"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    ws.add_data_validation(dv1); ws.add_data_validation(dv2)
    for i in range(4 * len(letters)):
        (dv1 if i % 2 == 0 else dv2).add(f"{L(first_grade + i)}2:{L(first_grade + i)}{len(qs) + 1}")
    ws.freeze_panes = "C2"
    wb.save(a.out)
    print(f"wrote {a.out}: {len(qs)} questions, {len(names)} models, answers in random order; key on the sheet 'key'")

if __name__ == "__main__":
    main()

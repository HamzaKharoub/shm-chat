#!/usr/bin/env python3
"""
generate_answers.py -- generator test, stage 1 ("ideal RAG"): each question gets the CORRECT sections (from the labels),
a self-hosted language model writes the answer as JSON with citations, and the answer is checked automatically.

  python generate_answers.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl \
         --model Qwen/Qwen3-14B [--tag qwen3_14b] [--dry-run] [--max-words 1500]
  Dev questions only. Test questions need --split test --final (scored once, settings fixed).

What goes into the prompt: for every gold document, every chunk whose section equals a gold section or lies below it
(same hit rule as eval_retrieval.py). Questions labelled only on document level get all chunks of the document.
The sections are handed over in document order; the prompt, the number of words and the decoding (greedy) are the same
for every model. Only the model changes.

Automatic checks (they do NOT grade the content):
  json_ok      the answer is valid JSON in the required form
  cited_valid  every cited source is one of the sections that were handed over (no invented sources)
  gold_cited   at least one cited source is a gold section (strict citation)
  found        the model says "fundet": true (in this stage the answer is always in the sections)
The content is graded by hand (two people: correct / partly correct / wrong) in the file gen_<tag>_grading.csv.
"""
import argparse, csv, json, re, sys, time, unicodedata
from pathlib import Path
import eval_retrieval as E

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

SYSTEM_SHORT = ("Du er en assistent for operatører på kontrolrummet på en cementfabrik. Du besvarer spørgsmål ud fra udsnit af "
          "virksomhedens standardprocedurer (SPP). Regler:\n"
          "- Svar kun ud fra de udleverede afsnit. Brug ikke din egen viden.\n"
          "- Kopier tal, enheder, navne og koder præcist, som de står i afsnittene.\n"
          "- Svar på dansk, kort og i den rækkefølge operatøren skal handle.\n"
          "- Hvis svaret ikke står i afsnittene, sæt \"fundet\" til false og lad \"svar\" være tom.\n"
          "- Angiv under \"kilder\" de afsnit, du har brugt, skrevet præcis som i kantet parentes, fx \"SPP-DK-XXX-00#6.2\".")
# prompt "full": second version -- asks for every step, number and warning the sections give; otherwise the same rules
SYSTEM_FULL = ("Du er en assistent for operatører på kontrolrummet på en cementfabrik. Du besvarer spørgsmål ud fra udsnit af "
          "virksomhedens standardprocedurer (SPP). Regler:\n"
          "- Svar kun ud fra de udleverede afsnit. Brug ikke din egen viden.\n"
          "- Kopier tal, enheder, navne og koder præcist, som de står i afsnittene.\n"
          "- Svar på dansk.\n"
          "- Gengiv ALLE trin, tal, grænseværdier, advarsler og betingelser fra de relevante afsnit, i den rækkefølge operatøren skal handle. "
          "Udelad intet, der har betydning for handlingen, og tilføj intet, der ikke står i afsnittene.\n"
          "- Har svaret flere trin, skriv dem som en nummereret liste inde i \"svar\" (brug \\n mellem trinene).\n"
          "- Hvis svaret ikke står i afsnittene, sæt \"fundet\" til false og lad \"svar\" være tom.\n"
          "- Angiv under \"kilder\" de afsnit, du har brugt, skrevet præcis som i kantet parentes, fx \"SPP-DK-XXX-00#6.2\".")
def system_prompt(version): return {"short": SYSTEM_SHORT, "full": SYSTEM_FULL}[version]
SYSTEM = SYSTEM_SHORT
USER = ("UDLEVEREDE AFSNIT\n{sections}\n\nSPØRGSMÅL\n{question}\n\n"
        "Svar kun med JSON i denne form og uden forklaring udenfor JSON:\n"
        '{{"fundet": true, "svar": "...", "kilder": ["<dokument-id>#<afsnitsnummer>"]}}')

def sec_of(c):
    s = c.get("section_number")
    if s: return str(s)
    return c["sections_overlapped"][0].split("#", 1)[1]

def gold_chunks(chunks, q, max_words):
    """chunks (in file order) that count as correct for question q, cut at max_words; returns (chunks, n_cut)"""
    sel = [c for c in chunks if E.is_hit(c, q)]
    out, words, cut = [], 0, 0
    for c in sel:
        w = len(c["text"].split())
        if out and words + w > max_words: cut += 1; continue
        out.append(c); words += w
    return out, cut

def render(sel):
    parts = []
    for c in sel:
        parts.append(f"[{c['doc_id']}#{sec_of(c)}] {c.get('doc_title', '')}\n{c['text'].strip()}")
    return "\n\n".join(parts)

def _valid(d):
    return isinstance(d, dict) and "fundet" in d and "svar" in d and "kilder" in d

def parse_answer(raw):
    """-> (dict or None, strict). strict=True: valid JSON in exactly the required form.
    Otherwise a repair is tried (strict=False): real line breaks inside the text, stray backslashes, "svar" given as a list
    of strings, one source given as a plain string. Cut-off answers and invented content are NOT repaired."""
    t = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m: return None, False
    body = m.group(0)
    try:
        d = json.loads(body)
        if _valid(d) and isinstance(d["kilder"], list) and isinstance(d["svar"], str): return d, True
    except Exception: pass
    try:
        d = json.loads(re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", body), strict=False)
    except Exception: return None, False
    if not _valid(d): return None, False
    if isinstance(d["svar"], list): d["svar"] = "\n".join(str(x) for x in d["svar"])
    if isinstance(d["kilder"], str): d["kilder"] = [d["kilder"]]
    if not isinstance(d["kilder"], list) or not isinstance(d["svar"], str): return None, False
    return d, False

def nfc(s): return unicodedata.normalize("NFC", s)

def check(raw, handed_ids, q, handed_chunks):
    """json_ok = strict JSON; usable = strict or repaired. cited_valid / gold_cited / found are computed on the usable answer.
    Source ids are compared after Unicode normalisation (the same letter can be stored composed or decomposed)."""
    d, strict = parse_answer(raw)
    if d is None: return {"json_ok": 0, "usable": 0, "cited_valid": 0, "gold_cited": 0, "found": 0, "answer": "", "sources": []}
    norm = {nfc(h): h for h in handed_ids}
    src = list(dict.fromkeys(nfc(str(s).strip()) for s in d["kilder"]))     # duplicates removed, order kept
    valid = bool(src) and all(s in norm for s in src)
    gold = False
    for s in src:
        if s in norm:
            doc, sec = norm[s].split("#", 1)
            gold = gold or E.is_hit({"doc_id": doc, "sections_overlapped": [norm[s]], "strategy": "heading"}, q)
    return {"json_ok": int(strict), "usable": 1, "cited_valid": int(valid), "gold_cited": int(gold), "found": int(d["fundet"] is True),
            "answer": d["svar"].strip(), "sources": src}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True); ap.add_argument("--questions", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--tag", default=None)
    ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--max-words", type=int, default=1500); ap.add_argument("--max-new", type=int, default=600)
    ap.add_argument("--prompt", choices=["short", "full"], default="short", help="prompt version (see STYLE): short = first version, full = asks for every step")
    ap.add_argument("--dry-run", action="store_true", help="show the prompts and their sizes; no model is loaded")
    ap.add_argument("--rescore", help="re-check the saved answers of an earlier run (gen_*.jsonl); no model is loaded")
    a = ap.parse_args()
    if a.split != "dev" and not a.final: sys.exit("Test questions are scored once, with fixed settings: add --final to run it.")
    tag = a.tag or re.sub(r"[^A-Za-z0-9]+", "_", a.model.split("/")[-1]).lower()
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    qs = [q for q in map(json.loads, open(a.questions, encoding="utf-8")) if q["split"] == a.split]
    jobs = []
    for q in qs:
        sel, cut = gold_chunks(chunks, q, a.max_words)
        handed = {f"{c['doc_id']}#{sec_of(c)}" for c in sel}
        jobs.append((q, sel, cut, handed))
    print(f"{len(qs)} {a.split} questions; handed sections per question:",
          [len(j[1]) for j in jobs], "| cut by --max-words:", [j[2] for j in jobs])
    empty = [j[0]["id"] for j in jobs if not j[1]]
    if empty: print("WARNING: no gold section found in the chunk file for", empty)
    def messages(q, sel): return [{"role": "system", "content": system_prompt(a.prompt)},
                                  {"role": "user", "content": USER.format(sections=render(sel), question=q["question"])}]
    if a.dry_run:
        q, sel, cut, handed = jobs[0]
        m = messages(q, sel)
        print("\n--- prompt for", q["id"], "---\n", m[0]["content"], "\n\n", m[1]["content"][:2500])
        print("\nwords per question:", [sum(len(c["text"].split()) for c in j[1]) for j in jobs]); return
    rows = []
    if a.rescore:
        byid = {j[0]["id"]: j for j in jobs}
        for l in open(a.rescore, encoding="utf-8"):
            r = json.loads(l); q, sel, cut, handed = byid[r["id"]]
            r.update(check(r["raw"], handed, q, sel)); rows.append(r)
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto").eval()
        dev0 = next(model.parameters()).device
        print("model loaded in", round(time.time() - t0, 1), "s; devices:", sorted(set(map(str, getattr(model, "hf_device_map", {"": "single"}).values()))), flush=True)
        extra = {"enable_thinking": False} if "qwen3" in a.model.lower() else {}
        jl = open(f"gen_{tag}.jsonl", "w", encoding="utf-8")
        for q, sel, cut, handed in jobs:
            text = tok.apply_chat_template(messages(q, sel), tokenize=False, add_generation_prompt=True, **extra)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).to(dev0)
            t1 = time.time()
            with torch.no_grad(): gen = model.generate(**ids, max_new_tokens=a.max_new, do_sample=False)
            raw = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            r = {"id": q["id"], "question": q["question"], "gold": q["gold_raw"], "n_sections": len(sel), "cut": cut,
                 "prompt_tokens": int(ids["input_ids"].shape[1]), "seconds": round(time.time() - t1, 1), "raw": raw}
            r.update(check(raw, handed, q, sel)); rows.append(r)
            jl.write(json.dumps(r, ensure_ascii=False) + "\n"); jl.flush()
            print(f"  {q['id']}: json {r['json_ok']} usable {r['usable']} cited_valid {r['cited_valid']} gold_cited {r['gold_cited']} found {r['found']} | {r['prompt_tokens']} tokens | {r['seconds']} s", flush=True)
        jl.close()
    with open(f"gen_{tag}_grading.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "question", "gold", "answer", "sources", "json_ok", "usable", "cited_valid", "gold_cited", "found", "grade_person1", "grade_person2", "comment", "raw_text_if_json_failed"])
        for r in rows:
            w.writerow([r["id"], r["question"], r["gold"], r["answer"], " ; ".join(r["sources"]), r["json_ok"], r["usable"], r["cited_valid"], r["gold_cited"], r["found"], "", "", "", ("" if r["usable"] else r["raw"][:2000])])
    n = len(rows)
    print(f"\n{tag}  split={a.split}  questions={n}  (stage 1: correct sections handed over)")
    for k in ("json_ok", "usable", "cited_valid", "gold_cited", "found"):
        print(f"  {k:<12} {sum(r[k] for r in rows)}/{n}" + ("   (strict JSON)" if k == "json_ok" else "   (strict or repaired)" if k == "usable" else ""))
    if not a.rescore: print(f"  mean time per question {sum(r['seconds'] for r in rows) / n:.1f} s; mean prompt {sum(r['prompt_tokens'] for r in rows) / n:.0f} tokens")
    print(f"grade the answers by hand in gen_{tag}_grading.csv (grade_person1 / grade_person2: correct, partly, wrong)")

if __name__ == "__main__":
    main()

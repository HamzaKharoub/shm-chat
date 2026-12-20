#!/usr/bin/env python3
"""
generate_answers_v6.py -- generator test. Two modes:

  --mode gold     stage 1: every question gets the CORRECT sections (from the labels)      [as generate_answers_v5.py]
  --mode ranking  stage 2: every question gets the top sections that the RETRIEVER returned (file from export_ranking.py)

  python generate_answers_v6.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl \
      --mode ranking --ranking ranking_hybrid_f2llm17b_rerank_dev.jsonl --top-sections 3 \
      --model Qwen/Qwen3-14B --prompt full --tag s2_qwen_full
  Options: --quant 4bit (one GPU, needs bitsandbytes), --dry-run (no model), --rescore gen_<tag>.jsonl (no model), --selftest.
  Dev questions only. Test questions need --split test --final.

Ranking mode: the ranked chunks are grouped into sections (a section = document id + section number, all its chunks, in
document order); the first --top-sections different sections in rank order are handed over, cut at --max-words in total.
Every row of the output stores the exact text that was handed over ("context"), the ids, whether a correct section was among
them ("gold_in_context"), retrieval seconds, generation seconds and whether the answer was cut off by --max-new.
Safeguards: the ranking file must be made for the same chunk text (hash), the same split and the same question ids; test
questions need --final; prompts and decoding are fixed (greedy); settings, hashes and library versions are saved in gen_<tag>.meta.json.
Automatic checks as before: json_ok (strict), usable (strict or repaired), cited_valid, gold_cited, found. In ranking mode
also: answered_without_gold = the model gave an answer although no correct section was in its context.
"""
import argparse, csv, hashlib, json, platform, re, sys, time, unicodedata
from pathlib import Path
import eval_retrieval as E

VERSION = "generate_answers v6"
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


def sha_chunks(chunks):
    return hashlib.sha256("\n".join(c["chunk_id"] + "\t" + c["text"] for c in chunks).encode("utf-8")).hexdigest()

def units_from_ranking(chunks, ranked_idx, n_sections, max_words):
    """first n_sections different (document id, section) units in rank order; all chunks of a unit in document order.
    ranked_idx = positions in the chunk file, best first. returns (selected chunks, n units cut by max_words)."""
    unit_of = lambda c: (c["doc_id"], sec_of(c))
    members = {}
    for c in chunks: members.setdefault(unit_of(c), []).append(c)
    order = []
    for i in ranked_idx:
        u = unit_of(chunks[i])
        if u not in order: order.append(u)
        if len(order) == n_sections: break
    sel, words, cut = [], 0, 0
    for u in order:
        uw = sum(len(c["text"].split()) for c in members[u])
        if sel and words + uw > max_words: cut += 1; continue
        sel += members[u]; words += uw
    return sel, cut

def selftest():
    q = {"id": "q", "doc_ids": ["D1"], "gold_sections": ["6"], "gold_raw": "6", "split": "dev"}
    mk = lambda d, s, t: {"chunk_id": f"{d}#{s}", "doc_id": d, "doc_title": d, "section_number": s, "sections_overlapped": [f"{d}#{s}"], "text": t, "strategy": "heading"}
    ch = [mk("D1", "6", "a b"), mk("D1", "6.1", "c d e"), mk("D1", "6.1", "f"), mk("D2", "6", "g h")]
    assert [c["text"] for c in units_from_ranking(ch, [3, 1, 3, 0], 2, 100)[0]] == ["g h", "c d e", "f"]
    assert len(units_from_ranking(ch, [1, 3], 5, 3)[0]) == 2 and units_from_ranking(ch, [1, 3], 5, 3)[1] == 1
    H = {"D1#6.1"}
    cases = {'{"fundet": true, "svar": "a", "kilder": ["D1#6.1"]}': (1, 1, 1, 1, 1),
             '{"fundet": true, "svar": ["a", "b"], "kilder": ["D1#6.1"]}': (0, 1, 1, 1, 1),
             '{"fundet": true, "svar": "x\ny", "kilder": ["D1#6.1"]}': (0, 1, 1, 1, 1),
             '{"fundet": true, "svar": "a\\   b", "kilder": ["D1#6.1"]}': (0, 1, 1, 1, 1),
             '{"fundet": true, "svar": "abc': (0, 0, 0, 0, 0),
             '{"fundet": true, "svar": "a", "kilder": ["D1#6.1#6.2"]}': (1, 1, 0, 0, 1),
             '{"fundet": false, "svar": "", "kilder": []}': (1, 1, 0, 0, 0),
             "no json at all": (0, 0, 0, 0, 0)}
    for raw, exp in cases.items():
        r = check(raw, H, q, [])
        got = (r["json_ok"], r["usable"], r["cited_valid"], r["gold_cited"], r["found"])
        assert got == exp, (raw, got, exp)
    assert SYSTEM_SHORT != SYSTEM_FULL and "kort" in SYSTEM_SHORT and "ALLE" in SYSTEM_FULL
    print("selftest OK:", VERSION)

def load_ranking(path, chunks, qs, split):
    lines = [json.loads(l) for l in open(path, encoding="utf-8")]
    if not lines or "meta" not in lines[0]: sys.exit("This is not a ranking file made by export_ranking.py (no meta line).")
    meta, rows = lines[0]["meta"], {r["id"]: r for r in lines[1:]}
    if meta["split"] != split: sys.exit(f"The ranking file is for the {meta['split']} questions, not for {split}.")
    if meta["chunks_sha"] != sha_chunks(chunks): sys.exit("The ranking file was made for a different chunk file (hash differs).")
    want = [q["id"] for q in qs]
    if sorted(want) != sorted(rows): sys.exit("The ranking file and the questions file do not contain the same question ids.")
    for r in rows.values():
        if len(r["ranked_idx"]) != len(r["ranked"]) or not r["ranked_idx"]: sys.exit(f"ranking for {r['id']} is empty or inconsistent")
        for i, cid in zip(r["ranked_idx"], r["ranked"]):
            if not (0 <= i < len(chunks)) or chunks[i]["chunk_id"] != cid:
                sys.exit(f"ranking for {r['id']}: position {i} does not match chunk id {cid} (wrong chunk file?)")
    return meta, rows

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--chunks"); ap.add_argument("--questions")
    ap.add_argument("--mode", choices=["gold", "ranking"], default="gold")
    ap.add_argument("--ranking", help="file made by export_ranking.py (mode ranking)")
    ap.add_argument("--top-sections", type=int, default=3)
    ap.add_argument("--model"); ap.add_argument("--tag")
    ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--max-words", type=int, default=1500)
    ap.add_argument("--max-new", type=int, default=None, help="default 600 for prompt short, 1500 for prompt full")
    ap.add_argument("--prompt", choices=["short", "full"], default="short")
    ap.add_argument("--quant", choices=["none", "4bit"], default="none", help="4bit: one GPU (requirement NFR-5), needs bitsandbytes")
    ap.add_argument("--allow-cpu", action="store_true", help="tests only: run without a GPU")
    ap.add_argument("--dry-run", action="store_true", help="show contexts and the first prompt; no model is loaded")
    ap.add_argument("--rescore", help="re-check the saved answers of an earlier run (gen_*.jsonl); no model is loaded")
    a = ap.parse_args()
    print(VERSION, flush=True)
    if a.selftest: selftest(); return
    if not (a.chunks and a.questions): sys.exit("--chunks and --questions are required")
    if a.mode == "ranking" and not a.ranking: sys.exit("--mode ranking needs --ranking <file from export_ranking.py>")
    if a.split != "dev" and not a.final: sys.exit("Test questions are scored once, with fixed settings: add --final to run it.")
    if not a.dry_run and not a.rescore and not (a.model and a.tag): sys.exit("--model and --tag are required")
    max_new = a.max_new or (1500 if a.prompt == "full" else 600)
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    qs = [q for q in map(json.loads, open(a.questions, encoding="utf-8")) if q["split"] == a.split]
    if not qs: sys.exit(f"no {a.split} questions found")
    rank_meta, rank_rows = (load_ranking(a.ranking, chunks, qs, a.split) if a.mode == "ranking" else (None, {}))
    jobs = []
    for q in qs:
        if a.mode == "gold": sel, cut = gold_chunks(chunks, q, a.max_words)
        else: sel, cut = units_from_ranking(chunks, rank_rows[q["id"]]["ranked_idx"], a.top_sections, a.max_words)
        handed = {f"{c['doc_id']}#{sec_of(c)}" for c in sel}
        gold_in = any(E.is_hit(c, q) for c in sel)
        jobs.append({"q": q, "sel": sel, "cut": cut, "handed": handed, "gold_in": gold_in,
                     "ret_s": rank_rows[q["id"]]["seconds"] if a.mode == "ranking" else 0.0})
    print(f"mode {a.mode} | {len(qs)} {a.split} questions | prompt {a.prompt} | max-new {max_new}")
    for j in jobs:
        words = sum(len(c["text"].split()) for c in j["sel"])
        print(f"  {j['q']['id']}: {len(j['handed'])} section(s), {words} words, correct section in context: {'yes' if j['gold_in'] else 'NO'}"
              + (f", {j['cut']} cut" if j["cut"] else "") + "  " + ", ".join(sorted(j["handed"]))[:150])
    empty = [j["q"]["id"] for j in jobs if not j["sel"]]
    if empty: sys.exit("EMPTY context for " + ", ".join(empty) + " -- stopped; check the chunk file and the labels.")
    if a.mode == "ranking": print(f"correct section in context: {sum(j['gold_in'] for j in jobs)}/{len(jobs)}")
    def messages(q, sel): return [{"role": "system", "content": system_prompt(a.prompt)},
                                  {"role": "user", "content": USER.format(sections=render(sel), question=q["question"])}]
    if a.dry_run:
        j = jobs[0]; m = messages(j["q"], j["sel"])
        print("\n--- prompt for", j["q"]["id"], "---\n", m[0]["content"], "\n\n", m[1]["content"][:2500]); return
    rows = []
    if a.rescore:
        byid = {j["q"]["id"]: j for j in jobs}
        for l in open(a.rescore, encoding="utf-8"):
            r = json.loads(l); j = byid[r["id"]]
            handed = set(r["handed_ids"]) if "handed_ids" in r else j["handed"]
            r.update(check(r["raw"], handed, j["q"], j["sel"])); r.setdefault("gold_in_context", int(j["gold_in"])); rows.append(r)
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        ngpu = torch.cuda.device_count()
        if ngpu < 1 and not a.allow_cpu: sys.exit("no GPU visible: run this as a Slurm job (not on the front-end)")
        gpus = [torch.cuda.get_device_name(i) for i in range(ngpu)]
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(a.model)
        if a.quant == "4bit":
            try:
                import bitsandbytes  # noqa: F401
                from transformers import BitsAndBytesConfig
            except Exception: sys.exit("--quant 4bit needs bitsandbytes: run  pip install bitsandbytes  in the venv first")
            if ngpu != 1: print(f"WARNING: {ngpu} GPUs are visible; the single-GPU test (NFR-5) must run with exactly 1 (use --gres=gpu:1)")
            model = AutoModelForCausalLM.from_pretrained(a.model, device_map={"": 0}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto").eval()
        dev0 = next(model.parameters()).device
        load_s = round(time.time() - t0, 1)
        print("model loaded in", load_s, "s; GPUs:", gpus, "; quantisation:", a.quant, flush=True)
        import transformers
        meta = {"version": VERSION, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "args": vars(a), "max_new_used": max_new,
                "system_prompt": system_prompt(a.prompt), "user_template": USER, "chunks_sha": sha_chunks(chunks),
                "ranking_meta": rank_meta, "gpus": gpus, "load_seconds": load_s, "python": platform.python_version(),
                "torch": torch.__version__, "transformers": transformers.__version__}
        Path(f"gen_{a.tag}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        extra = {"enable_thinking": False} if "qwen3" in a.model.lower() else {}
        jl = open(f"gen_{a.tag}.jsonl", "w", encoding="utf-8")
        for j in jobs:
            q, sel = j["q"], j["sel"]
            text = tok.apply_chat_template(messages(q, sel), tokenize=False, add_generation_prompt=True, **extra)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).to(dev0)
            t1 = time.time()
            with torch.no_grad(): gen = model.generate(**ids, max_new_tokens=max_new, do_sample=False)
            gen_s = round(time.time() - t1, 1)
            new_ids = gen[0][ids["input_ids"].shape[1]:]
            raw = tok.decode(new_ids, skip_special_tokens=True)
            r = {"id": q["id"], "question": q["question"], "gold": q["gold_raw"], "mode": a.mode, "prompt": a.prompt,
                 "n_sections": len(j["handed"]), "cut": j["cut"], "handed_ids": sorted(j["handed"]), "context": render(sel),
                 "gold_in_context": int(j["gold_in"]), "prompt_tokens": int(ids["input_ids"].shape[1]),
                 "retrieval_seconds": j["ret_s"], "seconds": gen_s, "total_seconds": round(j["ret_s"] + gen_s, 1),
                 "truncated": int(len(new_ids) >= max_new), "raw": raw}
            r.update(check(raw, j["handed"], q, sel)); rows.append(r)
            jl.write(json.dumps(r, ensure_ascii=False) + "\n"); jl.flush()
            print(f"  {q['id']}: json {r['json_ok']} usable {r['usable']} cited_valid {r['cited_valid']} gold_cited {r['gold_cited']} found {r['found']} "
                  f"| gold in context {r['gold_in_context']} | {r['prompt_tokens']} tokens | {gen_s} s" + (" | CUT OFF by max-new" if r["truncated"] else ""), flush=True)
        jl.close()
    tag = a.tag or Path(a.rescore).stem.replace("gen_", "")
    with open(f"gen_{tag}_grading.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["id", "question", "gold", "gold_in_context", "answer", "sources", "json_ok", "usable", "cited_valid", "gold_cited", "found", "grade_person1", "grade_person2", "comment", "raw_text_if_unusable"])
        for r in rows:
            w.writerow([r["id"], r["question"], r["gold"], r.get("gold_in_context", ""), r["answer"], " ; ".join(r["sources"]), r["json_ok"], r["usable"],
                        r["cited_valid"], r["gold_cited"], r["found"], "", "", "", ("" if r["usable"] else r["raw"][:2000])])
    n = len(rows)
    print(f"\n{tag}  mode={a.mode}  split={a.split}  questions={n}  prompt={rows[0].get('prompt', a.prompt)}  quant={a.quant if not a.rescore else '(rescored)'}")
    for k in ("json_ok", "usable", "cited_valid", "gold_cited", "found"):
        print(f"  {k:<12} {sum(r[k] for r in rows)}/{n}" + ("   (strict JSON)" if k == "json_ok" else "   (strict or repaired)" if k == "usable" else ""))
    if a.mode == "ranking":
        g = sum(r["gold_in_context"] for r in rows)
        ans = sum(1 for r in rows if r["usable"] and r["found"] and not r["gold_in_context"])
        nf = sum(1 for r in rows if r["usable"] and not r["found"] and not r["gold_in_context"])
        print(f"  correct section in context: {g}/{n} | no correct section in context: answered anyway {ans}, said 'not found' {nf}, unusable output {sum(1 for r in rows if not r['usable'] and not r['gold_in_context'])}")
    if not a.rescore:
        tot = [r["total_seconds"] for r in rows]
        print(f"  generation {sum(r['seconds'] for r in rows) / n:.1f} s mean | retrieval + generation {sum(tot) / n:.1f} s mean, {max(tot):.1f} s max | over 60 s (PR-5): {sum(t > 60 for t in tot)}/{n}"
              f" | cut off by max-new: {sum(r['truncated'] for r in rows)}")
    print(f"grade the answers by hand (build_grading_sheet_v3.py makes the sheet); raw answers in gen_{tag}.jsonl")

if __name__ == "__main__":
    main()

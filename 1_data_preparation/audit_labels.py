#!/usr/bin/env python3
"""
audit_labels.py -- make a sheet for checking the gold labels against the documents (label quality control).

  python audit_labels.py --questions questions.jsonl --chunks chunks\\chunks_heading_200w.jsonl --out label_audit.csv

For each question the sheet shows the question, the document, the gold section(s) and the first words of the text
in each gold section (the section itself and its sub-sections). NO retrieval result is shown, so the check cannot
be influenced by any score. Fill in the two last columns in Excel:
  answers_question : yes / partly / no   (does the shown text answer the question?)
  corrected_gold   : only when the answer is in other section(s) of the same document, e.g. "6.4, 6.7"
Open the Word file or the PDF to find the right section when the answer is no. Use the chunk file that still
contains the template sections (chunks_heading_200w.jsonl), so that sections 1-5 can be shown too.
"""
import argparse, csv, json, sys
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

def below(sec, g): return sec == g or sec.startswith(g + ".")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", required=True); ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", default="label_audit.csv"); ap.add_argument("--words", type=int, default=70)
    a = ap.parse_args()
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    rows = []
    for q in map(json.loads, open(a.questions, encoding="utf-8")):
        parts = []
        for g in (q["gold_sections"] or ["(document level)"]):
            texts = [c for c in chunks if c["doc_id"] in q["doc_ids"] and c.get("section_number") and below(c["section_number"], g)]
            if texts:
                body = " ".join(c["text"].split("\n\n", 1)[-1].split() for c in texts[:1]) if False else " ".join(texts[0]["text"].split("\n\n", 1)[-1].split())
                parts.append(f"[{g} {texts[0]['section_title']}] " + " ".join(body.split()[:a.words]) + (" ..." if len(body.split()) > a.words else ""))
            else:
                parts.append(f"[{g}] NO TEXT FOUND - the section does not exist or has no text of its own")
        rows.append([q["id"], q["split"], q["question"], ", ".join(q["doc_ids"]), q["gold_raw"], " || ".join(parts), "", ""])
    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["id", "split", "question", "document", "gold_now", "text_in_gold_section", "answers_question", "corrected_gold"]); w.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} questions to check")

if __name__ == "__main__":
    main()

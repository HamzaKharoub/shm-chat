#!/usr/bin/env python3
"""
embed_llm.py -- like embed_chunks.py, but for decoder-based embedding models (F2LLM-v2, harrier ...) that are too large
for one GPU. Loads the model with the transformers library, spreads it over the GPUs that Slurm gave the job
(device_map="auto"), takes the hidden state of the LAST non-padding token, L2-normalises it, and saves the same
file format as embed_chunks.py, so eval_retrieval.py reads it unchanged.

  python embed_llm.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl \
        --model codefuse-ai/F2LLM-v2-14B --instruction "Given a question, retrieve passages that can help answer the question." \
        --query-template "Instruct: {instruction}\\nQuery:{query}" --out emb_f2llm14b.npz

The query template and the instruction MUST be copied from the model card (no default on purpose). Chunks (passages) get
no instruction. No training. bfloat16. Settings that change the vectors are stored in the file (model, template,
instruction, max length, dtype, GPUs, time). Needs: pip install torch transformers accelerate numpy
"""
import argparse, hashlib, json, sys, time
import numpy as np

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True); ap.add_argument("--questions", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--instruction", required=True); ap.add_argument("--query-template", required=True,
                    help='must contain {instruction} and {query}, e.g. "Instruct: {instruction}\\nQuery:{query}" (copy from the model card)')
    ap.add_argument("--max-seq-len", type=int, default=1024); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    a = ap.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer
    tpl = a.query_template.replace("\\n", "\n")
    if "{instruction}" not in tpl or "{query}" not in tpl: sys.exit("--query-template needs {instruction} and {query}")
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8")]
    ptexts = [c["text"] for c in chunks]
    qtexts = [tpl.format(instruction=a.instruction, query=q["question"]) for q in qs]
    print("query example:", repr(qtexts[0]))
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model, torch_dtype=getattr(torch, a.dtype), device_map="auto").eval()
    print("model loaded in", round(time.time() - t0, 1), "s; devices:", sorted(set(map(str, getattr(model, "hf_device_map", {"": "single"}).values()))), flush=True)
    first_dev = next(model.parameters()).device
    n_cut = [0]; eos_missing = [0]

    @torch.no_grad()
    def encode(texts):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [None] * len(texts)
        for s in range(0, len(order), a.batch):
            idx = order[s:s + a.batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=a.max_seq_len, return_tensors="pt")
            full = tok([texts[i] for i in idx], truncation=False)["input_ids"]
            n_cut[0] += sum(len(f) > a.max_seq_len for f in full)
            enc = {k: v.to(first_dev) for k, v in enc.items()}
            h = model(**enc).last_hidden_state                       # (batch, tokens, dim)
            mask = enc["attention_mask"]
            pos = (mask * torch.arange(mask.shape[1], device=mask.device)).argmax(dim=1)   # last real token, works for left or right padding
            last_ids = enc["input_ids"][torch.arange(len(idx)), pos]
            if tok.eos_token_id is not None: eos_missing[0] += int((last_ids != tok.eos_token_id).sum())
            v = h[torch.arange(len(idx)), pos].float()
            v = torch.nn.functional.normalize(v, p=2, dim=1).cpu().numpy()
            for j, i in enumerate(idx): out[i] = v[j]
            print(f"  {min(s + a.batch, len(order))}/{len(order)}", end="\r", flush=True)
        print()
        return np.stack(out).astype(np.float32)

    t1 = time.time()
    ce = encode(ptexts); qe = encode(qtexts)
    secs = round(time.time() - t1, 1)
    print(f"texts cut at {a.max_seq_len} tokens: {n_cut[0]}; texts whose last token is not EOS: {eos_missing[0]} (should be 0)")
    meta = {"model": a.model, "query_prefix": tpl.replace("{instruction}", a.instruction).replace("{query}", ""), "passage_prefix": "",
            "instruction": a.instruction, "query_template": tpl, "max_seq_len": a.max_seq_len, "dtype": a.dtype,
            "device": f"{torch.cuda.device_count()} GPU(s) visible", "seconds": secs, "load_seconds": round(t1 - t0, 1), "chunks_file": a.chunks,
            "n_chunks": len(chunks), "texts_cut": n_cut[0], "eos_missing": eos_missing[0],
            "chunks_sha": hashlib.sha256("\n".join(c["chunk_id"] + "\t" + c["text"] for c in chunks).encode("utf-8")).hexdigest()}
    np.savez(a.out, chunk_ids=np.array([c["chunk_id"] for c in chunks]), chunk_emb=ce,
             q_ids=np.array([q["id"] for q in qs]), q_emb=qe, meta=json.dumps(meta))
    print(f"saved {a.out}: {len(chunks)} chunks, {len(qs)} questions, dim {ce.shape[1]}, encoding {secs} s")

if __name__ == "__main__":
    main()

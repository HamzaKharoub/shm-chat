#!/usr/bin/env python3
"""
embed_chunks.py -- encode the chunks and the questions with one embedding model and save them for eval_retrieval.py.

  python embed_chunks.py --chunks chunks\\chunks_heading_200w_notemplate.jsonl --questions questions.jsonl ^
        --model intfloat/multilingual-e5-large --query-prefix "query: " --passage-prefix "passage: " --out emb_e5large.npz

No training: the model is used as published. Needs  pip install sentence-transformers  (and a download of the model
the first time). Uses the GPU when there is one. All settings that change the vectors (model, prefixes, maximum
length) are stored in the file, so every run can be reproduced. Encoding time is stored too (efficiency, as in SEB).
Prefixes: multilingual-e5 needs "query: " / "passage: ". BGE-M3 needs none. For any other model use the prefix or
instruction that its model card prescribes for retrieval, and report it.
--model hash is a stand-in (hashed words, no semantics) used only to test the pipeline.
"""
import hashlib, argparse, json, re, sys, time, zlib
import numpy as np

def hash_encode(texts, dim=256):
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for r, t in enumerate(texts):
        for w in re.findall(r"\w+", t.casefold()): out[r, zlib.crc32(w.encode()) % dim] += 1.0
    n = np.linalg.norm(out, axis=1, keepdims=True); n[n == 0] = 1
    return out / n

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True); ap.add_argument("--questions", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--query-prefix", default=""); ap.add_argument("--passage-prefix", default="")
    ap.add_argument("--max-seq-len", type=int, default=512); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    a = ap.parse_args()
    chunks = [json.loads(l) for l in open(a.chunks, encoding="utf-8")]
    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8")]
    ptexts = [a.passage_prefix + c["text"] for c in chunks]; qtexts = [a.query_prefix + q["question"] for q in qs]
    t0 = time.time(); device = "hash"
    if a.model == "hash":
        ce, qe = hash_encode(ptexts), hash_encode(qtexts)
    else:
        from sentence_transformers import SentenceTransformer
        import torch
        device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
        m = SentenceTransformer(a.model, device=device); m.max_seq_length = a.max_seq_len
        print(f"model {a.model} on {device}; {len(ptexts)} chunks, {len(qtexts)} questions")
        ce = m.encode(ptexts, batch_size=a.batch, normalize_embeddings=True, show_progress_bar=True)
        qe = m.encode(qtexts, batch_size=a.batch, normalize_embeddings=True)
    secs = round(time.time() - t0, 1)
    meta = {"model": a.model, "query_prefix": a.query_prefix, "passage_prefix": a.passage_prefix, "max_seq_len": a.max_seq_len,
            "device": device, "seconds": secs, "chunks_file": a.chunks, "n_chunks": len(chunks),
            "chunks_sha": hashlib.sha256("\n".join(c["chunk_id"] + "\t" + c["text"] for c in chunks).encode("utf-8")).hexdigest()}
    np.savez(a.out, chunk_ids=np.array([c["chunk_id"] for c in chunks]), chunk_emb=np.asarray(ce, dtype=np.float32),
             q_ids=np.array([q["id"] for q in qs]), q_emb=np.asarray(qe, dtype=np.float32), meta=json.dumps(meta))
    print(f"saved {a.out}: {len(chunks)} chunks, {len(qs)} questions, dim {ce.shape[1]}, {secs} s on {device}")

if __name__ == "__main__":
    main()

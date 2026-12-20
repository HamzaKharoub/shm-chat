#!/bin/bash
#SBATCH --job-name=harrier27b
#SBATCH --partition=l4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=harrier27b_%j.log

cd ~/sppchat
source venv/bin/activate
export HF_HOME=$HOME/sppchat/hf_cache
export HF_HUB_OFFLINE=1
echo "GPUs for this job: $CUDA_VISIBLE_DEVICES"
nvidia-smi -L

C=chunks/chunks_heading_200w_notemplate.jsonl
Q=questions.jsonl

# Model card: last-token pooling, L2-normalised, queries get "Instruct: {task}\nQuery: {query}", documents get nothing, bf16.
python embed_llm.py --chunks $C --questions $Q \
  --model microsoft/harrier-oss-v1-27b \
  --instruction "Given a web search query, retrieve relevant passages that answer the query" \
  --query-template "Instruct: {instruction}\nQuery: {query}" \
  --batch 2 --out emb_harrier27b.npz

echo "=== dense ==="
python eval_retrieval.py --chunks $C --questions $Q --split dev --method dense --emb emb_harrier27b.npz --tag ailab_harrier27b

echo "=== hybrid (BM25 frozen settings + harrier) ==="
python eval_retrieval.py --chunks $C --questions $Q --split dev --method hybrid --emb emb_harrier27b.npz \
  --k1 2.0 --b 0.5 --prefix 5 --tag hybrid_harrier27b

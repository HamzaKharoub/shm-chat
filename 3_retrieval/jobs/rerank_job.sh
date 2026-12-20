#!/bin/bash
#SBATCH --job-name=rerank
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=rerank_%j.log

cd ~/sppchat
source venv/bin/activate
export HF_HOME=$HOME/sppchat/hf_cache
export HF_HUB_OFFLINE=1
echo "GPU for this job: $CUDA_VISIBLE_DEVICES"
nvidia-smi -L

C=chunks/chunks_heading_200w_notemplate.jsonl
Q=questions.jsonl
R=BAAI/bge-reranker-v2-m3

echo "=== 1. F2LLM-1.7B + reranker (top 30) ==="
python eval_retrieval.py --chunks $C --questions $Q --split dev --method dense --emb emb_f2llm17b.npz \
  --rerank $R --rerank-top 30 --tag f2llm17b_rerank

echo "=== 2. hybrid (BM25 frozen settings + F2LLM-1.7B) + reranker (top 30) ==="
python eval_retrieval.py --chunks $C --questions $Q --split dev --method hybrid --emb emb_f2llm17b.npz \
  --k1 2.0 --b 0.5 --prefix 5 --rerank $R --rerank-top 30 --tag hybrid_f2llm17b_rerank

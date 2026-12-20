#!/bin/bash
#SBATCH --job-name=s2retr
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=s2retr_%j.log

# Stage 2, step 1: retrieval (hybrid BM25 + F2LLM-1.7B, reranker over the top 30) -> ranking file for the generator.
# The settings are those of the earlier dev run "hybrid_f2llm17b_rerank"; --check-against proves that the ranking is identical.
cd ~/sppchat
source venv/bin/activate
export HF_HOME=$HOME/sppchat/hf_cache
export HF_HUB_OFFLINE=1
nvidia-smi -L

python export_ranking.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl --split dev \
  --method hybrid --emb emb_f2llm17b.npz --k1 2.0 --b 0.5 --prefix 5 \
  --rerank BAAI/bge-reranker-v2-m3 --rerank-top 30 --tag hybrid_f2llm17b_rerank \
  --check-against per_question_hybrid_f2llm17b_rerank_dev.csv

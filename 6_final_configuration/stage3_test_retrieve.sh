#!/bin/bash
#SBATCH --job-name=testretr
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=testretr_%j.log

# FINAL RUN, step 1: retrieval on the TEST questions. Settings fixed in final_config.txt; nothing is passed on the command line.
cd ~/sppchat
source venv/bin/activate
export HF_HOME=$HOME/sppchat/hf_cache
export HF_HUB_OFFLINE=1
nvidia-smi -L

python export_ranking.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl --split test --final \
  --method hybrid --emb emb_f2llm17b.npz --k1 2.0 --b 0.5 --prefix 5 \
  --rerank BAAI/bge-reranker-v2-m3 --rerank-top 30 --tag hybrid_f2llm17b_rerank

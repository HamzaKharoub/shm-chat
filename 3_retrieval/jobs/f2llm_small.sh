#!/bin/bash
#SBATCH --job-name=f2llm17b
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=f2llm17b_%j.log

cd ~/sppchat
source venv/bin/activate
export HF_HOME=$HOME/sppchat/hf_cache
export HF_HUB_OFFLINE=1
echo "GPU for this job: $CUDA_VISIBLE_DEVICES"
nvidia-smi -L

python embed_llm.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl \
  --model codefuse-ai/F2LLM-v2-1.7B \
  --instruction "Given a question, retrieve passages that can help answer the question." \
  --query-template "Instruct: {instruction}\nQuery: {query}" \
  --out emb_f2llm17b.npz

python eval_retrieval.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl \
  --split dev --method dense --emb emb_f2llm17b.npz --tag ailab_f2llm17b

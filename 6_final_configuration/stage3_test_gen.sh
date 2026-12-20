#!/bin/bash
#SBATCH --job-name=testgen
#SBATCH --partition=l4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=testgen_%j.log

# FINAL RUN, step 2: the generator on the TEST questions. One L4, 4-bit (NFR-5). Settings fixed in final_config.txt;
# nothing is passed on the command line, so nothing can be tuned by accident.
cd ~/sppchat
source venv/bin/activate
export HF_HOME=$HOME/sppchat/hf_cache
export HF_HUB_OFFLINE=1
nvidia-smi -L
R=ranking_hybrid_f2llm17b_rerank_test.jsonl
if [ ! -f "$R" ]; then echo "ranking file $R is missing: run stage3_test_retrieve.sh first"; exit 1; fi
python generate_answers_v6.py --selftest || exit 1

python generate_answers_v6.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl \
  --mode ranking --ranking "$R" --top-sections 3 --model Qwen/Qwen3-14B --tag test_qwen_full_4bit --prompt full \
  --quant 4bit --split test --final

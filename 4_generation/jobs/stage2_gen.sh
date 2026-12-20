#!/bin/bash
#SBATCH --job-name=s2gen
#SBATCH --partition=l4
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=s2gen_%j.log

# Stage 2, step 2: the generator reads the ranking file (dev questions only).
#   sbatch stage2_gen.sh <model> <tag> <prompt: short|full> [extra options for generate_answers_v6.py]
# examples (the resources can be changed on the command line):
#   sbatch stage2_gen.sh Qwen/Qwen3-14B s2_qwen_full full
#   sbatch stage2_gen.sh Qwen/Qwen3-14B s2_qwen_short short
#   sbatch --gres=gpu:4 --mem=128G --time=03:00:00 stage2_gen.sh utter-project/EuroLLM-22B-Instruct-2512 s2_euro_full full
#   sbatch --gres=gpu:1 --mem=64G stage2_gen.sh Qwen/Qwen3-14B s2_qwen_full_4bit full --quant 4bit      (single L4, NFR-5)
if [ "$#" -lt 3 ]; then echo "usage: sbatch stage2_gen.sh <model> <tag> <short|full> [options]"; exit 1; fi
MODEL="$1"; TAG="$2"; PROMPT="$3"; shift 3
cd ~/sppchat
source venv/bin/activate
export HF_HOME=$HOME/sppchat/hf_cache
export HF_HUB_OFFLINE=1
nvidia-smi -L
R=ranking_hybrid_f2llm17b_rerank_dev.jsonl
if [ ! -f "$R" ]; then echo "ranking file $R is missing: run stage2_retrieve.sh first"; exit 1; fi
python generate_answers_v6.py --selftest || exit 1

python generate_answers_v6.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl \
  --mode ranking --ranking "$R" --top-sections 3 --model "$MODEL" --tag "$TAG" --prompt "$PROMPT" --split dev "$@"

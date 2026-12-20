#!/bin/bash
#SBATCH --job-name=gen_qwen14
#SBATCH --partition=l4
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=gen_qwen3_14b_%j.log

cd ~/sppchat
source venv/bin/activate
export HF_HOME=$HOME/sppchat/hf_cache
export HF_HUB_OFFLINE=1
echo "GPUs for this job: $CUDA_VISIBLE_DEVICES"
nvidia-smi -L

# Stage 1 (correct sections handed over), dev questions only
python generate_answers.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl \
  --model Qwen/Qwen3-14B --tag qwen3_14b --split dev

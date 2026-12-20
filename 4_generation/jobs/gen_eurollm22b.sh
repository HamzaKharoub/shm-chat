#!/bin/bash
#SBATCH --job-name=gen_euro22
#SBATCH --partition=l4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=gen_eurollm22b_%j.log

cd ~/sppchat
source venv/bin/activate
export HF_HOME=$HOME/sppchat/hf_cache
export HF_HUB_OFFLINE=1
echo "GPUs for this job: $CUDA_VISIBLE_DEVICES"
nvidia-smi -L

# Stage 1 (correct sections handed over), dev questions only
python generate_answers.py --chunks chunks/chunks_heading_200w_notemplate.jsonl --questions questions.jsonl \
  --model utter-project/EuroLLM-22B-Instruct-2512 --tag eurollm22b --split dev

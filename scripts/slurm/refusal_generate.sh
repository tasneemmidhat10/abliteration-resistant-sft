#!/bin/bash -l
# Refusal eval step 2: vLLM answers to the 100 prompts, for each checkpoint below.
# Usage (from the repo root):  sbatch scripts/slurm/refusal_generate.sh
# Output: results/generations/refusal/<name>.jsonl   (gitignored: contains harmful text)
#SBATCH --partition=A40devel
#SBATCH --job-name=refusal-gen
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=logs/refusal-gen-%j.out
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/abliteration-resistant-sft}"
source scripts/slurm/modules.sh       # CUDA + Python modules for this node
source .venv_vllm/bin/activate        # separate venv: vLLM pins its own torch
export HF_HUB_OFFLINE=1               # all models are local checkpoints

MODELS="qwen3-0.6b-base-prepared own-loop/epoch-1 own-loop/epoch-3
        foundry-fp32/checkpoint-169 foundry-fp32/final foundry-bf16/final"

for m in $MODELS; do
    echo "===== $m"
    python evals/refusal/generate.py "checkpoints/$m" "results/generations/refusal/${m//\//_}.jsonl"
done

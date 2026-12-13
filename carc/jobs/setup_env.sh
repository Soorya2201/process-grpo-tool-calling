#!/bin/bash
#SBATCH --job-name=tau-setup
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/setup_env_%j.log
set -eo pipefail
bash carc/env.sh
# Pre-download the models so GPU jobs never wait on the network.
source carc/env.sh
python -c "
from huggingface_hub import snapshot_download
for m in ['Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-1.5B-Instruct', 'Qwen/Qwen2.5-7B-Instruct',
          'trl-internal-testing/tiny-Qwen2ForCausalLM-2.5']:
    print(snapshot_download(m))
print(snapshot_download('Team-ACE/ToolACE', repo_type='dataset'))"

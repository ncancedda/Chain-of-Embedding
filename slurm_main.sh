#!/bin/bash
#SBATCH --job-name=CoE_main
#SBATCH --gres=gpu:8
#SBATCH --time=24:00:00    
#SBATCH --cpus-per-task=32
#SBATCH --mem=1000G
#SBATCH --account=srai
#SBATCH --qos=srai_high
#SBATCH --output=/home/ncan/Chain-of-Embedding/logs/CoE_main-%j.log
#SBATCH --error=/home/ncan/Chain-of-Embedding/logs/CoE_main-%j.err

export PROJECT_PATH="/home/ncan/Chain-of-Embedding"
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
export PYTHONPATH=/home/ncan/miniconda3/envs/coeeval/lib/python3.10/site-packages:$PYTHONPATH

/home/ncan/miniconda3/envs/coeeval/bin/python /home/ncan/Chain-of-Embedding/main.py \
    --model_name Llama-3.1-8B-Instruct \
    --dataset "gsm8k_after_testset_converted" \
    --print_model_parameter \
    --save_output \
    --save_coe_score \
    --save_cotk_score \
    --cotk_gamma 0.8 \
    --save_hidden_states \
    --use_cached_outputs \
    --token_aggregation "first" \
    --no_dialogs

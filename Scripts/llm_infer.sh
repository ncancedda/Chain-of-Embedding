#!/usr/bin/bash

export PROJECT_PATH="/home/ncan/Chain-of-Embedding"
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

model_name="Llama-3.1-8B-Instruct"
dataset_list=(math)

for i in ${dataset_list[*]}; do
    python main.py --model_name $model_name \
                        --dataset "$i" \
                        --print_model_parameter \
                        --save_output \
                        --save_coe_score \
                        --save_coe_figure
done

# --save_hidden_states \

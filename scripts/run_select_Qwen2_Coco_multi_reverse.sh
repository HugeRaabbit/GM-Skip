#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

MODEL_PATH="path/to/Qwen2-VL-7B-Instruct"
VAL_IMAGE_DIR="path/to/Coco/val2017"
VAL_ANN_PATH="path/to/Coco/annotations/instances_val2017.json"

RATIO=0.9
SAMPLE_SIZE=100
SEED=42

echo "Starting Qwen2-VL Block Removal Search..."
echo "Ratio: $RATIO, Sample Size: $SAMPLE_SIZE"

python Qwen2_7b_Coco_multi.py \
    --model_path "$MODEL_PATH" \
    --image_dir "$VAL_IMAGE_DIR" \
    --ann_path "$VAL_ANN_PATH" \
    --ratio $RATIO \
    --sample_size $SAMPLE_SIZE \
    --seed $SEED

echo "Experiment Finished."
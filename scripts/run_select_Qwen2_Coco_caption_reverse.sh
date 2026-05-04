#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

MODEL_PATH="path/to/Qwen2-VL-7B-Instruct"
VAL_JSON="path/to/Coco/annotations/captions_train2014_subset_val.json"
VAL_IMAGES="path/to/Coco/subset_val"
RESULT_DIR="path/to/Coco/caption_results"

RATIO=0.9
TOTAL_BLOCKS=28

echo "Starting Qwen2-VL COCO Caption Greedy Search..."
echo "Target Ratio: $RATIO"

python Qwen2_7b_Coco_caption.py \
    --model_path "$MODEL_PATH" \
    --val_json "$VAL_JSON" \
    --val_images "$VAL_IMAGES" \
    --result_dir "$RESULT_DIR" \
    --ratio $RATIO \
    --total_blocks $TOTAL_BLOCKS

echo "Task Completed."
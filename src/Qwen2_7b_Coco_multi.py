import os
import torch
import random
import json
import gc
import re
import argparse
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from copy import deepcopy
from nltk.corpus import wordnet as wn
from skip_utils.utils import block_remove_qwen2vl 

def parse_args():
    parser = argparse.ArgumentParser(description="Qwen2-VL Block Removal Evaluation")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--ann_path", type=str, required=True)
    parser.add_argument("--ratio", type=float, default=0.9)
    parser.add_argument("--sample_size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--total_blocks", type=int, default=28)
    return parser.parse_args()

def is_wordnet_match(pred_token, gt_token):
    pred_parts = pred_token.lower().strip().split()
    gt_parts = gt_token.lower().strip().split()
    for pred_word in pred_parts:
        pred_syn = wn.synsets(pred_word, pos=wn.NOUN)
        for gt_word in gt_parts:
            gt_syn = wn.synsets(gt_word, pos=wn.NOUN)
            for ps in pred_syn:
                for gs in gt_syn:
                    if ps == gs or (ps.wup_similarity(gs) is not None and ps.wup_similarity(gs) > 0.9):
                        return True
    return False

def evaluate_model(removal_list, model, processor, args, img_data):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if len(removal_list) > 0:
        eval_model = block_remove_qwen2vl(deepcopy(model), removal_list)
    else:
        eval_model = deepcopy(model)
    
    eval_model = eval_model.to(device).eval()

    random.seed(args.seed)
    sampled_ids = random.sample(list(img_data['img_id_to_file'].keys()), args.sample_size)
    acc_list = []

    for img_id in tqdm(sampled_ids, desc=f"Evaluating removal {removal_list}", leave=False):
        try:
            image_path = os.path.join(args.image_dir, img_data['img_id_to_file'][img_id])
            image = Image.open(image_path).convert("RGB")
            gt_objects = [img_data['cat_id_to_name'][cid] for cid in img_data['img_id_to_anns'][img_id]]
            
            conversation = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What objects are in this image? List all objects using nouns."}]}
            ]
            
            text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = processor(text=[text_prompt], images=[image], padding=True, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = eval_model.generate(**inputs, max_new_tokens=30, return_dict_in_generate=True)
            
            gen_ids = outputs.sequences
            trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
            pred_text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0].strip()

            # Parsing
            numbered_format = bool(re.match(r"^\d+\.\s", pred_text))
            pred_objects = []
            if numbered_format:
                for line in pred_text.split("\n"):
                    match = re.match(r"^\d+\.\s*(.*)", line.strip())
                    if match: pred_objects.append(match.group(1).lower())
            elif "," in pred_text:
                pred_objects = [item.strip().lower() for item in pred_text.split(",") if item.strip()]
            else:
                pred_objects = [item.strip().lower() for item in pred_text.split() if item.strip()]
            
            matched = sum(1 for gt_obj in gt_objects if any(is_wordnet_match(pred, gt_obj) for pred in pred_objects))
            acc_list.append(matched / len(gt_objects) if gt_objects else 0.0)
            
        except Exception as e:
            print(f"Error image {img_id}: {e}")
            continue

    final_acc = sum(acc_list) / len(acc_list) if acc_list else 0.0
    del eval_model
    torch.cuda.empty_cache()
    gc.collect()
    return final_acc

def main():
    args = parse_args()
    
    # 1. Load Data
    with open(args.ann_path, 'r') as f:
        coco_ann = json.load(f)
    
    img_data = {
        'img_id_to_file': {img['id']: img['file_name'] for img in coco_ann['images']},
        'img_id_to_anns': {},
        'cat_id_to_name': {cat['id']: cat['name'] for cat in coco_ann['categories']}
    }
    for ann in coco_ann['annotations']:
        img_data['img_id_to_anns'].setdefault(ann['image_id'], []).append(ann['category_id'])

    # 2. Load Model
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True
    )

    os.makedirs("skip_logs", exist_ok=True)
    max_remove = int(args.total_blocks * args.ratio)
    log_path = f"skip_logs/qwen2vl_ratio_{args.ratio}_s{args.sample_size}.log"

    with open(log_path, "w") as log_file:
        log_file.write(f"=== Multi-object detection, ratio={args.ratio}, max={max_remove} ===\n")
        
        removal_list = []
        baseline_acc = evaluate_model([], model, processor, args, img_data)
        log_file.write(f"Baseline accuracy: {baseline_acc:.2%}\n")
        log_file.flush()

        while len(removal_list) < max_remove:
            candidates = [i for i in range(args.total_blocks) if i not in removal_list]
            best_block, best_acc = None, -1.0

            for block in tqdm(candidates, desc=f"Step {len(removal_list)+1}/{max_remove}"):
                acc = evaluate_model(removal_list + [block], model, processor, args, img_data)
                log_file.write(f"Test {removal_list + [block]} => Acc: {acc:.2%}\n")
                log_file.flush()
                if acc >= best_acc:
                    best_block, best_acc = block, acc

            if best_block is not None:
                removal_list.append(best_block)
                log_file.write(f"Selected: {best_block} (Acc: {best_acc:.2%})\n")
                log_file.write(f"Current List: {removal_list}\n" + "="*40 + "\n")
                log_file.flush()
            else:
                break

if __name__ == "__main__":
    main()
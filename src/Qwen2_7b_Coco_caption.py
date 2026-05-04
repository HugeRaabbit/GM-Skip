import os
import torch
import json
import gc
import argparse
from PIL import Image
from tqdm import tqdm
from copy import deepcopy
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from skip_utils.utils import block_remove_qwen2vl 
from pycocotools.coco import COCO
from pycocoevalcap.eval import COCOEvalCap

def parse_args():
    parser = argparse.ArgumentParser(description="Qwen2-VL COCO Caption Block Removal")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--val_json", type=str, required=True)
    parser.add_argument("--val_images", type=str, required=True)
    parser.add_argument("--result_dir", type=str, default="./results")
    parser.add_argument("--ratio", type=float, default=0.9)
    parser.add_argument("--total_blocks", type=int, default=28)
    return parser.parse_args()

def evaluate_model_for_coco_caption(removal_list, model, processor, args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Prepare Model
    if len(removal_list) > 0:
        eval_model = block_remove_qwen2vl(deepcopy(model), removal_list)
    else:
        eval_model = deepcopy(model)
    eval_model = eval_model.to(device).eval()

    # 2. Load COCO
    coco_gt = COCO(args.val_json)
    image_ids = [img['id'] for img in coco_gt.dataset['images']]
    coco_image_map = {img['id']: img['file_name'] for img in coco_gt.dataset['images']}

    # 3. Generate Captions
    results = []
    for image_id in tqdm(image_ids, desc=f"Eval {removal_list}", leave=False):
        try:
            image_path = os.path.join(args.val_images, coco_image_map[image_id])
            image = Image.open(image_path).convert("RGB")

            conversation = [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": "Describe this image in one sentence."}]
            }]
            
            text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = processor(text=[text_prompt], images=[image], padding=True, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = eval_model.generate(**inputs, max_new_tokens=20, return_dict_in_generate=True)
            
            gen_ids = outputs.sequences
            trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
            caption_text = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0].strip()
            
            results.append({"image_id": image_id, "caption": caption_text})
        except Exception as e:
            print(f"Error processing image {image_id}: {e}")

    # 4. Save and Evaluate
    os.makedirs(args.result_dir, exist_ok=True)
    temp_name = f"temp_res_{hash(tuple(removal_list))}.json"
    res_path = os.path.join(args.result_dir, temp_name)
    
    with open(res_path, "w") as f:
        json.dump(results, f)

    coco_dt = coco_gt.loadRes(res_path)
    coco_eval = COCOEvalCap(coco_gt, coco_dt)
    coco_eval.evaluate()
    
    cider_score = coco_eval.eval.get('CIDEr', 0.0)
    
    if os.path.exists(res_path):
        os.remove(res_path)

    # 5. Memory Cleanup
    del eval_model
    torch.cuda.empty_cache()
    gc.collect()

    return cider_score

def main():
    args = parse_args()

    # Init Processor and Model
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True
    )

    os.makedirs("skip_logs", exist_ok=True)
    max_remove = int(args.total_blocks * args.ratio)
    log_path = f"skip_logs/qwen2vl_caption_ratio_{args.ratio}.log"

    with open(log_path, "w") as log_file:
        log_file.write(f"Greedy Removal Search | Ratio: {args.ratio} | Max Blocks: {max_remove}\n")
        
        removal_list = []
        # Baseline
        baseline_cider = evaluate_model_for_coco_caption([], model, processor, args)
        log_file.write(f"Baseline CIDEr: {baseline_cider:.4f}\n" + "="*40 + "\n")
        log_file.flush()

        while len(removal_list) < max_remove:
            candidates = [i for i in range(args.total_blocks) if i not in removal_list]
            best_block, best_cider = None, -1.0

            for block in tqdm(candidates, desc=f"Step {len(removal_list)+1}"):
                cider = evaluate_model_for_coco_caption(removal_list + [block], model, processor, args)
                log_file.write(f"  Test {removal_list + [block]} => CIDEr: {cider:.4f}\n")
                log_file.flush()
                
                if cider >= best_cider:
                    best_block, best_cider = block, cider

            if best_block is not None:
                removal_list.append(best_block)
                log_file.write(f"Selected: {best_block}, CIDEr: {best_cider:.4f}\n")
                log_file.write(f"List: {removal_list}\n" + "-"*20 + "\n")
                log_file.flush()
            else:
                break

if __name__ == "__main__":
    main()
# GM-Skip

## 📖 Usage

### 1. Multi-Object Detection
*   **Script:** `Qwen2_7b_Coco_multi.py`
*   **Run:** `bash run_select_Qwen2_Coco_multi_reverse.sh`

### 2. Image Captioning
*   **Script:** `Qwen2_7b_Coco_caption.py`
*   **Run:** `bash run_select_Qwen2_Coco_caption_reverse.sh`

## ⚙️ Configuration
You can adjust the following parameters inside the `.sh` files:
*   `RATIO`: Target percentage of blocks to remove (e.g., `0.9` for 90%).
*   `SAMPLE_SIZE`: Number of images to sample per iteration.
*   `CUDA_VISIBLE_DEVICES`: Specify the GPU ID .

## 📂 Structure
*   `*.py`: Core greedy search logic.
*   `*.sh`: Entry points for experiment configuration.

---

# Qwen2-VL Block Removal & Efficiency Evaluation

This repository provides tools to evaluate the redundancy of Transformer blocks in **Qwen2-VL** models. It uses a greedy search algorithm to identify and remove blocks while monitoring performance impact on vision-language tasks.

## 🚀 Key Features
*   **Layer Pruning:** Automated greedy search to find the optimal subset of blocks to remove.
*   **Detection Task:** Evaluates object listing accuracy using **WordNet** semantic similarity.
*   **Captioning Task:** Measures generation quality using the **CIDEr** metric via `pycocoevalcap`.
*   **Decoupled Configuration:** Shell scripts (`.sh`) manage environments and hyperparameters, keeping Python logic clean.

## 📊 Dataset: MS COCO
The benchmarks are performed on the **Common Objects in Context (COCO)** dataset.
*   **Official Website:** [cocodataset.org](https://cocodataset.org/)
*   **Images:** [2017 Val images](http://images.cocodataset.org/zips/val2017.zip)
*   **Annotations:** [2017 Train/Val annotations](http://images.cocodataset.org/annotations/annotations_trainval2017.zip)

## 🛠️ Installation
```bash
pip install torch transformers pillow tqdm nltk pycocotools pycocoevalcap
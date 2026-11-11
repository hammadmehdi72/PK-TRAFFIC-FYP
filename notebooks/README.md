# Notebooks

Run on Google Colab or Kaggle with a T4 GPU. The `_kaggle` versions are the same pipelines adapted to Kaggle paths.

| Notebook | Purpose |
|---|---|
| `train_eval_qwen_v3_colab.ipynb` | **Final Qwen2-VL v3**: LoRA rank 32 with rare-class oversampling, then evaluation on Subset B |
| `train_eval_yolo26_subsetB_colab.ipynb` | **Final YOLO26m**: training, confidence selection on validation, evaluation on Subset B |
| `train_qwen2vl_lora_colab.ipynb` | Qwen2-VL v2 training (LoRA rank 16) |
| `evaluate_qwen_lora_colab.ipynb` | evaluate a trained Qwen LoRA adapter on Subset B |
| `train_yolo26_colab.ipynb` | first YOLO26 training run |
| `video_demo_yolo_qwen_colab.ipynb` | video demo: YOLO26 tracking with Qwen counts every 2 seconds |
| `*_kaggle.ipynb` | Kaggle versions of the above |

The YOLO26 v2 pipeline (more qingqi and donkey cart data) is in `../yolo26_v2/`.

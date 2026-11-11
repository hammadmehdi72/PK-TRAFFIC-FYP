# Trained models

Stored with Git LFS. Run `git lfs install` before cloning, or `git lfs pull` after cloning.

| File | Model | Notes |
|---|---|---|
| `yolo26_best.pt` | YOLO26m, fine-tuned from COCO weights | 8 classes, 640 px input; use confidence 0.25 (chosen on validation) |
| `qwen_vehicle_lora_v3.zip` | LoRA adapter (rank 32) for Qwen2-VL-7B-Instruct | trained with 4-bit QLoRA (Unsloth); unzip and load on top of the base model |

```python
from ultralytics import YOLO
model = YOLO("models/yolo26_best.pt")
result = model.predict("street.jpg", conf=0.25, imgsz=640)[0]
print({model.names[int(c)]: int((result.boxes.cls == c).sum()) for c in result.boxes.cls.unique()})
```

For Qwen2-VL inference with the adapter, see `notebooks/train_eval_qwen_v3_colab.ipynb` (evaluation cells).

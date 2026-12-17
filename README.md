# VLM_LLaVA_OneVision

**Phase 2 item `LLaVA_OneVision (+ VLM_Scene_Reasoning)` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled FL36 data; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| LLaVA_OneVision (+ VLM_Scene_Reasoning) | M06 semantics.visual_language_understanding | none here (public pretrained weights) | inference only | pass | 0.790 (1 seed) |

## Method

LLaVA-OneVision 0.5B (llava-hf/llava-onevision-qwen2-0.5b-ov-hf, fp16, greedy) answers object-count, object-existence (half present / half absent) and left-of questions generated from the FL36 boxes.

Paper: Li et al., LLaVA-OneVision (arXiv:2408.03326)

## Results (FL36 test images (300), questions generated from the GT boxes)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| vlm_llava_ov | 777 | pass | exist_acc_FL36 | 0.790 | - -> - | 0.05 | count_acc=0.117, count_majority_baseline=0.147, parse_rate=1.000, peak_vram_gb=1.980 |

Reference - left / right relation (VLM_Scene_Reasoning):

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| vlm_scene_llava | 777 | fail(below_min) | left_right_acc_FL36 | 0.495 | - -> - | 0.03 | parse_rate=1.000, questions=293, peak_vram_gb=1.980 |

S verdict rule (S-infer / S-run): loads, runs on every sample with finite output, and the value is at least the job's minimum (stored in `results/<run>/result.json`); nothing is trained.

## Weights (Release v1.0)

No trained weights: the public pretrained weights named under Method are downloaded at run time and are not redistributed here.

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python vlm_count.py --item LLaVA_OneVision --hf llava-hf/llava-onevision-qwen2-0.5b-ov-hf --name vlm_llava_ov
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- FL36 is synthetic and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.

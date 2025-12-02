import os
import pickle
import json
import random
import argparse
from typing import List
import torch
import copy
import math
import numpy as np
from tqdm import tqdm
# from llava.utils import rank0_print
from pathlib import Path
import torch.distributed as dist

def rank0_print(*args):
    if dist.is_initialized():
        if dist.get_rank() == 0:
            print(f"Rank {dist.get_rank()}: ", *args)
    else:
        print(*args)

def normalize_angle(angle):
    return angle % 360

def sample_from_space(X):
    return X[torch.randint(0, X.size(0), (1,))]

def tensor_to_str(traj_tensor):
    traj_str = ""
    for i, traj in enumerate(traj_tensor):
        if i == traj_tensor.size(0) - 1:
            traj_str += f"({traj[0].item():.2f}, {traj[1].item():.2f})"
        else:
            traj_str += f"({traj[0].item():.2f}, {traj[1].item():.2f}), "
    return traj_str


def build_sharegpt_item(sample: dict, use_cot: bool, cam_order: List[str], abs_images: bool = False, abs_media_dir: str = "") -> dict:
    """Build one ShareGPT-style multimodal item with images.

    - user content: N x <image> + system_prompt
    - assistant: answer (use_cot=True) or traj_answer (use_cot=False)
    - images: list of relative paths (joined at train time via --media_dir)
    """
    image_rel_paths = []
    image_path_dict = sample.get('image_path') or {}
    for cam in cam_order:
        p = image_path_dict.get(cam)
        if p:
            image_rel_paths.append(p)

    # convert to absolute paths if requested
    if abs_images and image_rel_paths:
        base = os.path.expanduser(abs_media_dir)
        image_paths = [os.path.join(base, rel) for rel in image_rel_paths]
    else:
        image_paths = image_rel_paths

    image_tokens = "".join(["<image>"] * len(image_paths)) if image_paths else ""
    user_content = f"{image_tokens}{sample.get('system_prompt', '')}"
    assistant_content = sample.get('answer') if use_cot else sample.get('traj_answer')

    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content or ""},
        ],
        "images": image_paths,
    }


def build_colar_item(sample: dict, cam_order: List[str], abs_images: bool = False, abs_media_dir: str = "") -> dict:
    """Build one CoLaR-style item:
    - question: N x <image> + system_prompt
    - steps: chain-of-thought style reasoning (use sample['answer'])
    - answer: final concise answer (use sample['traj_answer'])
    - images: list of relative/absolute paths (for multimodal training)
    """
    image_rel_paths = []
    image_path_dict = sample.get('image_path') or {}
    for cam in cam_order:
        p = image_path_dict.get(cam)
        if p:
            image_rel_paths.append(p)

    if abs_images and image_rel_paths:
        base = os.path.expanduser(abs_media_dir)
        image_paths = [os.path.join(base, rel) for rel in image_rel_paths]
    else:
        image_paths = image_rel_paths

    image_tokens = "".join(["<image>"] * len(image_paths)) if image_paths else ""
    question = f"{sample.get('system_prompt', '')}"
    steps = sample.get('answer') or ""       # reasoning
    final_answer = sample.get('traj_answer') or ""  # concise output
    return {
        "question": question,
        "steps": steps,
        "answer": final_answer,
        "images": image_paths,
    }


def convert_pdr_dataset(
    pkl_path: str,
    out_dir: str,
    sample_size: int = 10000,
    seed: int = 42,
    abs_images: bool = False,
    abs_media_dir: str = "~/datasets",
    gen_colar: bool = False,
):
    """Convert ReasonPlan PDR pickle to two JSON files for LLaMA-Factory.

    - CoT file: uses system_prompt -> answer
    - Plain file: uses system_prompt -> traj_answer
    - Images: CAM_* in fixed order, relative paths preserved
    - (optional) CoLaR JSONL: question/steps/answer (+ images)
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    # filter valid samples
    valid = []
    for ex in data:
        if not isinstance(ex, dict):
            continue
        if not ex.get("system_prompt"):
            continue
        if not isinstance(ex.get("image_path"), dict):
            continue
        if not ex.get("traj_answer"):
            continue
        if not ex.get("answer"):
            continue
        valid.append(ex)

    random.seed(seed)
    random.shuffle(valid)
    sample_set = valid[:sample_size]
    comp_set = valid[sample_size:]

    cam_order = [
        "CAM_FRONT",
        "CAM_FRONT_LEFT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
    ]

    cot_items = []
    plain_items = []
    for ex in sample_set:
        cot_items.append(build_sharegpt_item(ex, use_cot=True, cam_order=cam_order, abs_images=abs_images, abs_media_dir=abs_media_dir))
        plain_items.append(build_sharegpt_item(ex, use_cot=False, cam_order=cam_order, abs_images=abs_images, abs_media_dir=abs_media_dir))

    cot_items_comp = []
    plain_items_comp = []
    for ex in comp_set:
        cot_items_comp.append(build_sharegpt_item(ex, use_cot=True, cam_order=cam_order, abs_images=abs_images, abs_media_dir=abs_media_dir))
        plain_items_comp.append(build_sharegpt_item(ex, use_cot=False, cam_order=cam_order, abs_images=abs_images, abs_media_dir=abs_media_dir))

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    sample_suffix = f"{sample_size//1000}k" if sample_size % 1000 == 0 else f"{sample_size}"
    comp_count = len(comp_set)
    comp_suffix = f"{comp_count//1000}k" if comp_count % 1000 == 0 else f"{comp_count}"
    abs_tag = "_abs" if abs_images else ""

    cot_path = os.path.join(out_dir, f"pdr_cot_{sample_suffix}{abs_tag}.json")
    plain_path = os.path.join(out_dir, f"pdr_plain_{sample_suffix}{abs_tag}.json")
    cot_path_comp = os.path.join(out_dir, f"pdr_cot_comp_{comp_suffix}{abs_tag}.json")
    plain_path_comp = os.path.join(out_dir, f"pdr_plain_comp_{comp_suffix}{abs_tag}.json")

    with open(cot_path, "w", encoding="utf-8") as f:
        json.dump(cot_items, f, ensure_ascii=False, indent=2)

    with open(plain_path, "w", encoding="utf-8") as f:
        json.dump(plain_items, f, ensure_ascii=False, indent=2)

    with open(cot_path_comp, "w", encoding="utf-8") as f:
        json.dump(cot_items_comp, f, ensure_ascii=False, indent=2)

    with open(plain_path_comp, "w", encoding="utf-8") as f:
        json.dump(plain_items_comp, f, ensure_ascii=False, indent=2)

    rank0_print(f"Wrote {cot_path} with {len(cot_items)} samples")
    rank0_print(f"Wrote {plain_path} with {len(plain_items)} samples")
    rank0_print(f"Wrote {cot_path_comp} with {len(cot_items_comp)} samples (complement)")
    rank0_print(f"Wrote {plain_path_comp} with {len(plain_items_comp)} samples (complement)")
    colar_paths = ()

    if gen_colar:
        # Build CoLaR items for both sample and complement sets
        colar_items = [build_colar_item(ex, cam_order=cam_order, abs_images=abs_images, abs_media_dir=abs_media_dir) for ex in sample_set]
        colar_items_comp = [build_colar_item(ex, cam_order=cam_order, abs_images=abs_images, abs_media_dir=abs_media_dir) for ex in comp_set]

        colar_path = os.path.join(out_dir, f"pdr_colar_{sample_suffix}{abs_tag}.jsonl")
        colar_path_comp = os.path.join(out_dir, f"pdr_colar_comp_{comp_suffix}{abs_tag}.jsonl")

        with open(colar_path, "w", encoding="utf-8") as f:
            for item in colar_items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        with open(colar_path_comp, "w", encoding="utf-8") as f:
            for item in colar_items_comp:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        rank0_print(f"Wrote {colar_path} with {len(colar_items)} samples (CoLaR)")
        rank0_print(f"Wrote {colar_path_comp} with {len(colar_items_comp)} samples (CoLaR complement)")
        colar_paths = (colar_path, colar_path_comp)

    return (cot_path, plain_path, cot_path_comp, plain_path_comp) + colar_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert ReasonPlan PDR to LLaMA-Factory ShareGPT JSON")
    parser.add_argument(
        "--pkl",
        type=str,
        default="/mnt/user2/fanhu2/workspace/ReasonPlan/ReasonPlan_PDR/train_final.pkl",
        help="Path to train_final.pkl",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/mnt/user2/fanhu2/workspace/LLaMA-Factory/data/pdr_dataset",
        help="Output directory for JSON files",
    )
    parser.add_argument("--sample_size", type=int, default=10000, help="Number of samples to export")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--abs_images", action="store_true", help="Use absolute image paths in output")
    parser.add_argument("--abs_media_dir", type=str, default="~/datasets/Bench2Drive", help="Base dir for absolute images (used with --abs_images)")
    parser.add_argument("--gen_colar", action="store_true", help="Also export CoLaR-format JSONL (question/steps/answer + images)")
    args = parser.parse_args()

    convert_pdr_dataset(
        args.pkl,
        args.out_dir,
        sample_size=args.sample_size,
        seed=args.seed,
        abs_images=args.abs_images,
        abs_media_dir=args.abs_media_dir,
        gen_colar=args.gen_colar,
    )
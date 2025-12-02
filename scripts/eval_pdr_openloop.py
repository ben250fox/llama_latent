import os
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
import sys
sys.path.append("/mnt/user2/fanhu2/workspace/LLaMA-Factory/")
from scripts.vision_process import process_vision_info
import ast
import json
import argparse
import warnings
from typing import List
import time

# ========== CUDA 环境设置 ==========
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # 仅使用 GPU 1
warnings.filterwarnings("ignore")

import numpy as np
from tqdm import tqdm

import torch
from PIL import Image
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoProcessor,
    AutoModelForVision2Seq,
)


def load_vlm(model_path: str, sft_path: str = "", device: str = "cuda"):
    """加载多模态大模型与处理器"""
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=False
    )
    processor = AutoProcessor.from_pretrained(model_path)

    # ✅ 加载 SFT 微调后的模型，A100 用 bfloat16
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
    )

    model.to(device)
    model.eval()
    return tokenizer, processor, model


def build_user_message_with_images(system_prompt: str, image_paths: List[str]) -> List[dict]:
    """构建多模态对话输入（图片 + 文本）"""
    content = []
    for p in image_paths:
        content.append({"type": "image", "image": p})
    content.append({"type": "text", "text": system_prompt})
    return [{"role": "user", "content": content}]


def parse_traj_from_text(text: str) -> np.ndarray:
    """解析输出中的轨迹格式"""
    try:
        seg = text.split("planning trajectory should be:")[-1].strip(". ")
        traj = np.array(ast.literal_eval(f"[{seg}]"), dtype=float)
        return traj
    except Exception:
        return np.empty((0, 2), dtype=float)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate LoRA-tuned Qwen2.5-VL on PDR val set (open-loop)"
    )
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument(
        "--sft_path",
        type=str,
        default="",
        help="Optional path to LoRA output dir from LLaMA-Factory",
    )
    parser.add_argument(
        "--val_pkl",
        type=str,
        default="/mnt/user2/fanhu2/workspace/ReasonPlan/ReasonPlan_PDR/val_final.pkl",
    )
    parser.add_argument(
        "--media_dir",
        type=str,
        default="/mnt/user2/fanhu2/datasets/Bench2Drive",
        help="Root to join relative image paths",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/mnt/user2/fanhu2/workspace/outputs/1028/pdr_orin_full",
    )
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ========== 加载验证集 ==========
    import pickle
    with open(args.val_pkl, "rb") as f:
        val_data = pickle.load(f)

    if args.max_samples and args.max_samples > 0:
        val_data = val_data[: args.max_samples]

    tokenizer, processor, model = load_vlm(args.base_model, args.sft_path, device=args.device)

    cam_order = [
        "CAM_FRONT",
        "CAM_FRONT_LEFT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
    ]

    all_errors, per_frame_errors = [], []
    all_response_times, all_output_tokens = [], []

    jsonl_path = os.path.join(args.output_dir, "pred_gt_results.jsonl")
    jsonl_file = open(jsonl_path, "a", encoding="utf-8")

    print(f"Loaded {len(val_data)} samples. Start evaluating...")

    # ========== 主循环 ==========
    with torch.inference_mode(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
        for idx, ex in enumerate(tqdm(val_data, desc="Evaluating")):
            if not isinstance(ex, dict):
                continue

            system_prompt = ex.get("system_prompt", "")
            format_instruction = (
                "Please output the final planning trajectory strictly in the following format:\n"
                "To sum up, the future planning trajectory should be: (x1, y1), (x2, y2), (x3, y3), ...\n"
                "Example: To sum up, the future planning trajectory should be: "
                "(-0.00, 1.71), (0.00, 4.90), (0.00, 8.84), (0.01, 12.86), (0.01, 16.81), (0.01, 20.75).\n"
                "Do not output any explanations or extra text."
            )
            system_prompt = f"{system_prompt.strip()}\n\n{format_instruction}"
            image_path_dict = ex.get("image_path", {})
            traj_answer = ex.get("traj_answer", "")

            gt = parse_traj_from_text(traj_answer)
            if gt.size == 0:
                continue

            # 拼接图像路径
            image_paths = []
            for cam in cam_order:
                rel = image_path_dict.get(cam)
                if rel:
                    full = os.path.join(os.path.expanduser(args.media_dir), rel)
                    if os.path.isfile(full):
                        image_paths.append(full)
            if len(image_paths) == 0:
                continue

            # 构建带图片的多模态输入
            messages = build_user_message_with_images(system_prompt, image_paths)
            chat_text = processor.apply_chat_template(
                [messages],
                add_generation_prompt=True,
                tokenize=False,
            )
            image_inputs, video_inputs = process_vision_info([messages])
            # ✅ 修复 image token：先去掉模板自动插入的，再替换成标准格式

            # 编码输入
            inputs = processor(
                text=chat_text,
                images=image_inputs,
                video=video_inputs,
                padding = True,
                return_tensors="pt",
            )
            inputs = inputs.to(model.device)

            # 模型推理
            start_time = time.time()
            generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            end_time = time.time()

            all_response_times.append(end_time - start_time)
            all_output_tokens.append(generated_ids.shape[1])
            print("Input length:", inputs["input_ids"].shape[1])
            print("Generated length:", generated_ids.shape[1])
            print("Difference:", generated_ids.shape[1] - inputs["input_ids"].shape[1])
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            # 解码输出文本
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            pred = parse_traj_from_text(output_text[0])

            # ✅ 实时写入 JSONL
            record = {
                "id": idx,
                "question": system_prompt,
                "images": image_paths,
                "ground_truth_text": traj_answer,
                "model_output_text": output_text,
                "gt_traj": gt.tolist() if gt.size > 0 else [],
                "pred_traj": pred.tolist() if pred.size > 0 else [],
            }
            jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            jsonl_file.flush()

            # 计算误差
            if pred.size != 0 and pred.shape == gt.shape:
                err = np.linalg.norm(pred - gt, axis=-1)
                all_errors.append(err.mean())
                per_frame_errors.append(err)

    jsonl_file.close()

    # ========== 汇总统计 ==========
    summary = {}
    if len(all_errors) > 0:
        per_frame = np.stack(per_frame_errors, axis=0)
        summary["mean_l2"] = float(np.mean(all_errors))
        summary["mean_l2_per_frame"] = per_frame.mean(axis=0).tolist()
        summary["l2_1s"] = float(per_frame[:, :2].mean()) if per_frame.shape[1] >= 2 else float(per_frame.mean())
        summary["l2_2s"] = float(per_frame[:, :4].mean()) if per_frame.shape[1] >= 4 else float(per_frame.mean())
        summary["l2_3s"] = float(per_frame[:, :6].mean()) if per_frame.shape[1] >= 6 else float(per_frame.mean())
        summary["mean_response_time"] = float(np.mean(all_response_times))
        summary["mean_output_tokens"] = float(np.mean(all_output_tokens))
    else:
        summary = {
            "mean_l2": None,
            "mean_l2_per_frame": [],
            "l2_1s": None,
            "l2_2s": None,
            "l2_3s": None,
            "mean_response_time": None,
            "mean_output_tokens": None,
        }

    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("✅ Evaluation complete. Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

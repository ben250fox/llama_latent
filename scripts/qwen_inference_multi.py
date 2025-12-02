from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from scripts.vision_process import process_vision_info
import json
from tqdm import tqdm

import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Run unified single/multi-process inference with vLLM for Qwen-VL")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--output_path", type=str, required=True, help="Path to the output JSON file")
    # parser.add_argument("--output_dir", type=str, required=True, help="Directory to save individual results")
    
    return parser.parse_args()

def main():
    args = parse_args()
    # # default: Load the model on the available device(s)
    # model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    #     "/slow_share/zengfanhu/pretrained/Qwen2.5-VL-7B", torch_dtype="auto", device_map="auto"
    # )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype="auto", device_map="auto"
    )

    # We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
    # model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    #     "Qwen/Qwen2.5-VL-7B-Instruct",
    #     torch_dtype=torch.bfloat16,
    #     attn_implementation="flash_attention_2",
    #     device_map="auto",
    # )


    # messages = [
    #     {
    #         "role": "user",
    #         "content": [
    #             {
    #                 "type": "image",
    #                 "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
    #             },
    #             {"type": "text", "text": "Describe this image."},
    #         ],
    #     }
    # ]


    # # default processor
    # processor = AutoProcessor.from_pretrained("/slow_share/liyou/MLLM_Reasoning/model_ckpt/Qwen2.5-VL-72B")

    # The default range for the number of visual tokens per image in the model is 4-16384.
    # You can set min_pixels and max_pixels according to your needs, such as a token range of 256-1280, to balance performance and cost.
    # min_pixels = 1280*28*28
    # max_pixels = 16384*28*28
    processor = AutoProcessor.from_pretrained("/slow_share/zengfanhu/pretrained/Qwen2.5-VL-7B")

    with open('generate_dataset/llvip/qwen7b_val_shuffle_multi.json', 'r') as f:
        json_data = json.load(f)

    messages = json_data
    generated_texts = []
    output_data = []
    for message in tqdm(messages, desc='Inference...'):
        # message['content'][2]['text'] =  message['content'][2]['text'] + ' Try to avoid concentrating on the question of color difference.'
        
        # Preparation for inference
        text = processor.apply_chat_template(
            [message], tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info([message])
        
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)

        # Inference: Generation of the output
        # generated_ids = model.generate(**inputs, max_new_tokens=1024, temperature=0.5, top_p=0.9)
        generated_ids = model.generate(**inputs, max_new_tokens=2048)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        new_item = {
            "image": message['content'][0]['image'],
            "content": [
            {   "type": "text", 
                "text": output_text
            }

            ]
        }
        output_data.append(new_item)
        with open(args.output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    main()
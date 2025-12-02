import json
import re
import os

# 输入文件路径
json_path = "/mnt/user2/fanhu2/workspace/pdr_cot_comp_193353_abs.json"
output_path = "LLaMA-Factory/data/pdr_dataset/pdr_cot_comp_193353_abs.json"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
# 读取原始 JSON
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# 定义正则，用于匹配 <image> 占位符（包括空格）
image_pattern = re.compile(r"<image><image><image><image><image><image>", re.IGNORECASE)

# 递归清除函数
def clean_text(obj):
    if isinstance(obj, str):
        return image_pattern.sub("", obj)
    elif isinstance(obj, list):
        return [clean_text(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: clean_text(v) for k, v in obj.items()}
    else:
        return obj

# 清理数据
cleaned_data = clean_text(data)

# 保存新文件
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

print(f"✅ 已清理完成，结果保存到: {output_path}")


import os
import re
import shutil

# 路径配置
script_dir = r"datas\toow"

inFilePath = r"datas\仿真输入"
outDir = script_dir  # 输出到 ./仿真参数获取 文件夹下


def parse_label_to_filename(label: str) -> str:
    """
    将目录标签解析为输出文件名。
    例：
      "多层煤岩无裂隙"           -> "多层煤岩_0_0_0.txt"
      "多层煤岩带裂隙7.5_20.5_90" -> "多层煤岩_7.5_20.5_90.txt"
    """
    if "无裂隙" in label:
        # 提取岩性名称（"无裂隙"之前的部分）
        lithology = label.replace("无裂隙", "")
        return f"{lithology}_0_0_0.txt"

    # 匹配 "带裂隙" 后面的参数，如 "7.5_20.5_90"
    match = re.match(r'(.+?)带裂隙(.+)', label)
    if match:
        lithology = match.group(1)  # e.g. "多层煤岩"
        params = match.group(2)     # e.g. "7.5_20.5_90"
        return f"{lithology}_{params}.txt"

    # 兜底：直接使用原标签
    return f"{label}.txt"


def extract_label_from_path(file_path: str, base_path: str) -> str:
    """
    从完整路径中逐级查找匹配标签特征的目录名。
    标签特征：包含"带裂隙"或"无裂隙"。
    例：
      .../密度变化阵列/多层煤岩带裂隙7.5_20.5_90/Console1/too_w.txt
      -> 返回 "多层煤岩带裂隙7.5_20.5_90"
    """
    rel = os.path.relpath(file_path, base_path)
    parts = rel.split(os.sep)
    for part in parts:
        if "带裂隙" in part or "无裂隙" in part:
            return part
    return None


def main():
    if not os.path.exists(inFilePath):
        print(f"输入路径不存在: {inFilePath}")
        return

    os.makedirs(outDir, exist_ok=True)

    found_count = 0
    skipped = 0
    for root, dirs, files in os.walk(inFilePath):
        if "too_w.txt" in files:
            full_path = os.path.join(root, "too_w.txt")
            label = extract_label_from_path(root, inFilePath)

            if label is None:
                print(f"[跳过] 无法识别标签: {full_path}")
                skipped += 1
                continue

            out_filename = parse_label_to_filename(label)
            dst = os.path.join(outDir, out_filename)

            shutil.copy2(full_path, dst)
            print(f"[{found_count + 1}] {label}  ->  {out_filename}")
            found_count += 1

    print(f"\n共处理 {found_count} 个 too_w.txt 文件，跳过 {skipped} 个，输出到: {outDir}")


if __name__ == "__main__":
    main()


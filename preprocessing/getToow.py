
import os
import re
import shutil

# Path configuration
script_dir = r"data\toow"

inFilePath = r"data\仿真输入"
outDir = script_dir  # Output into the ./仿真参数获取 folder


def parse_label_to_filename(label: str) -> str:
    """
    Parse a directory label into an output file name.
    Examples:
      "多层煤岩无裂隙"           -> "多层煤岩_0_0_0.txt"
      "多层煤岩带裂隙7.5_20.5_90" -> "多层煤岩_7.5_20.5_90.txt"
    """
    if "无裂隙" in label:
        # Extract the lithology name (the part before "无裂隙")
        lithology = label.replace("无裂隙", "")
        return f"{lithology}_0_0_0.txt"

    # Match the parameters after "带裂隙", e.g. "7.5_20.5_90"
    match = re.match(r'(.+?)带裂隙(.+)', label)
    if match:
        lithology = match.group(1)  # e.g. "多层煤岩"
        params = match.group(2)     # e.g. "7.5_20.5_90"
        return f"{lithology}_{params}.txt"

    # Fallback: use the original label directly
    return f"{label}.txt"


def extract_label_from_path(file_path: str, base_path: str) -> str:
    """
    Walk through the full path to find the directory name that matches the label pattern.
    Label pattern: contains "带裂隙" or "无裂隙".
    Example:
      .../密度变化阵列/多层煤岩带裂隙7.5_20.5_90/Console1/too_w.txt
      -> returns "多层煤岩带裂隙7.5_20.5_90"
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



import os
import sys
from collections import defaultdict

import numpy as np
from scipy.interpolate import interp1d
from tqdm import tqdm

# Paths
os.chdir(os.path.dirname(os.path.abspath(__file__)))
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, ".."))

from seismic.seismic_class import seismicData

# ============================================================
# Configuration
# ============================================================

# Height label -> fracture segment position (1-based index; subtract 1 to get 0-based when used)
highDict = {
    "7.5": [40, 105]
}

# Chunk flush threshold: write to disk when the accumulated data exceeds this size
CHUNK_SIZE = 100 * 10000  # Flush once 1,000,000 samples are reached

# Target output dimensions
TARGET_RECEIVERS = 8
TARGET_TIME_POINTS = 400


# ============================================================
# Data reading
# ============================================================

def readToow(inFile: str):
    """
    Read a TOOW space-separated txt data file.
    File format: column 1 is time, subsequent columns are the waveforms of each receiver.
    Data repeats periodically in time; each period is one depth scan point.

    Returns:
        list[seismicData]: each element is the acoustic data of one depth scan point
    """
    with open(inFile, "r", encoding="utf-8") as f:
        data = f.readlines()
    inDataArr = []
    for i in data:
        runData = i.replace("\n", "")
        runData = runData.split(" ")
        appendData = []
        for j in runData:
            if j == "":
                continue
            appendData.append(float(j))
        inDataArr.append(appendData)
    inDataArr = np.array(inDataArr, dtype=float)

    # Find the time repetition period (number of time points per depth scan point)
    for index in range(1, len(inDataArr)):
        if inDataArr[index][0] == inDataArr[0][0]:
            break

    outData = []
    for i in range(len(inDataArr) // index):
        newSeismicData = seismicData()
        newSeismicData.setTime(list(inDataArr[i * index:(i + 1) * index, 0]))
        for j in range(1, len(inDataArr[0])):
            newSeismicData.addData(list(inDataArr[i * index:(i + 1) * index, j]))
        outData.append(newSeismicData)
    return outData


# ============================================================
# Data conversion and preprocessing
# ============================================================

def resize_1d_array(arr, new_x_res):
    """Interpolate a 1D array to a new length"""
    original_x_res = len(arr)
    x_original = np.linspace(0, 1, original_x_res)
    x_new = np.linspace(0, 1, new_x_res)
    interpolator = interp1d(x_original, arr)
    return interpolator(x_new)


def seismic_to_matrix(sd: seismicData, target_time_points: int = TARGET_TIME_POINTS,
                      target_receivers: int = TARGET_RECEIVERS):
    """
    Convert a seismicData object into a standardized (target_receivers x target_time_points) matrix.

    Steps:
    1. Extract the waveform data of each receiver
    2. Scale proportionally to the target number of time points using the original duration
    3. Interpolate to the target length
    4. Normalize globally to [-1, 1]
    """
    time_arr = np.array(sd.getTime())
    original_duration = time_arr[-1] - time_arr[0]
    target_duration = 0.0144  # Reference unified duration for simulation/field data

    data_matrix = np.array(sd.getDataMatrix())  # shape: (n_receivers, n_timepoints)
    n_receivers, n_original = data_matrix.shape

    # Scale proportionally
    scaling_size = int(original_duration * target_time_points / target_duration)

    out_data = np.zeros((target_receivers, target_time_points))
    actual_receivers = min(n_receivers, target_receivers)

    for i in range(actual_receivers):
        scaling_data = resize_1d_array(data_matrix[i], scaling_size)
        if scaling_size > target_time_points:
            out_data[i, :] = scaling_data[:target_time_points]
        else:
            out_data[i, :scaling_size] = scaling_data

    # Normalize globally to [-1, 1]
    max_val = np.max(np.abs(out_data))
    if max_val > 1e-10:
        out_data = out_data / max_val

    return out_data


def _normalize_rowwise(data: np.ndarray) -> np.ndarray:
    """Normalize the whole 8x400 matrix to [-1, 1] by its maximum absolute value.

    Preserves amplitude contrast between channels; pre/post are normalized independently to keep cross-domain amplitude differences.
    """
    max_abs = np.max(np.abs(data))
    if max_abs < 1e-10:
        return data
    return data / max_abs


# ============================================================
# File matching logic
# ============================================================

def parse_filename(filename: str):
    """
    Parse a TOOW file name.
    Format: lithology_heightLabel_extensionLabel_fractureDensityLabel.txt

    Returns:
        dict: {
            'filename': original file name,
            'lithology': lithology,
            'height_label': height label (str),
            'extension_label': extension label (float),
            'density_label': fracture density label (float),
        }
    """
    name = filename[:-4]  # Strip .txt
    parts = name.rsplit('_', 3)  # Split at most 3 times from the right, since lithology names may contain underscores
    if len(parts) < 4:
        raise ValueError(f"无法解析文件名: {filename}")
    return {
        'filename': filename,
        'lithology': parts[0],
        'height_label': parts[1],
        'extension_label': float(parts[2]),
        'density_label': float(parts[3]),
    }


def can_match(a: dict, b: dict):
    """
    Check whether two files can be paired.

    Rules:
    - Height labels are equal, or one of them is "0" (wildcard)
    - One side's extension label and fracture density label are both >= the other side's
    - Strictly greater in at least one dimension (avoids two-way pairing for identical files)

    Returns:
        (post, pre, height_key) if matched
        None if not matched
        post: the file with larger labels (after fracturing)
        pre:  the file with smaller labels (before fracturing)
        height_key: height label used to look up the fracture segment (prefers the non-"0" side)
    """
    h_a, h_b = a['height_label'], b['height_label']

    # Check the height label
    if h_a != h_b and h_a != '0' and h_b != '0':
        return None  # Height mismatch and neither is a wildcard

    ext_a, ext_b = a['extension_label'], b['extension_label']
    den_a, den_b = a['density_label'], b['density_label']

    # Determine which side is larger
    if ext_a >= ext_b and den_a >= den_b and (ext_a > ext_b or den_a > den_b):
        post, pre = a, b
    elif ext_b >= ext_a and den_b >= den_a and (ext_b > ext_a or den_b > den_a):
        post, pre = b, a
    else:
        return None  # Neither dominates the other

    # Determine the actual height label (prefer non-"0")
    height_key = post['height_label'] if post['height_label'] != '0' else pre['height_label']

    return post, pre, height_key


# ============================================================
# Chunked flushing
# ============================================================

def _maybe_flush(accumulator: list, out_dir: str, prefix: str,
                 counter: list, max_size: int = CHUNK_SIZE):
    """Save the accumulator to npy and clear it when it exceeds the limit"""
    if len(accumulator) > max_size:
        path = os.path.join(out_dir, f'{prefix}_{counter[0]}.npy')
        np.save(path, np.array(accumulator, dtype=object), allow_pickle=True)
        counter[0] += 1
        accumulator.clear()


def _flush_remainder(accumulator: list, out_dir: str, prefix: str, counter: list):
    """Save the remaining data in the accumulator"""
    if accumulator:
        path = os.path.join(out_dir, f'{prefix}_{counter[0]}.npy')
        np.save(path, np.array(accumulator, dtype=object), allow_pickle=True)


# ============================================================
# Main pipeline
# ============================================================

def main():
    # Switch to the script directory to make relative paths correct
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    outDir = r'..\data\preprocess\toow'
    os.makedirs(outDir, exist_ok=True)

    toowDir = r'..\data\toow'
    files = [f for f in os.listdir(toowDir) if f.endswith('.txt')]

    if not files:
        print("错误: data\\toow 中没有找到 .txt 文件")
        return

    # 1. Parse all file names
    parsed_files = []
    for f in files:
        try:
            parsed_files.append(parse_filename(f))
        except ValueError as e:
            print(f"警告: {e}，跳过")

    print(f"共解析 {len(parsed_files)} 个 TOOW 文件")

    # 2. Group by lithology
    lithology_groups = defaultdict(list)
    for pf in parsed_files:
        lithology_groups[pf['lithology']].append(pf)

    print(f"岩性分组: {list(lithology_groups.keys())}")
    for lith, group in lithology_groups.items():
        labels = [(p['height_label'], p['extension_label'], p['density_label']) for p in group]
        print(f"  {lith}: {len(group)} 个文件, 标签: {labels}")

    # 3. For each lithology group, find all matching pairs and process them
    total_matched_pairs = 0
    total_samples = 0

    for lithology, group in tqdm(lithology_groups.items(), desc='处理岩性组', unit='group'):
        n = len(group)
        pairs_in_group = 0

        # All data pairs in this lithology group share accumulators, output grouped by height label
        accumulators = {}  # {height_key: (data_list, counter_list)}

        for i in range(n):
            for j in range(i + 1, n):
                a, b = group[i], group[j]
                match_result = can_match(a, b)
                if match_result is None:
                    continue

                post, pre, height_key = match_result

                # Check whether the height label is in highDict
                if height_key not in highDict:
                    print(f"  警告: 高度标签 '{height_key}' 不在 highDict 中，跳过配对 "
                          f"({pre['filename']} → {post['filename']})")
                    continue

                fracture_range = highDict[height_key]
                # Convert to 0-based indices
                frac_start = fracture_range[0] - 1
                frac_end = fracture_range[1] - 1

                pairs_in_group += 1
                print(f"  匹配: {pre['filename']} (压前) → {post['filename']} (压后), "
                      f"高度={height_key}, 压裂段=[{frac_start}, {frac_end}] (0-based)")

                # Initialize the accumulator for this height label
                if height_key not in accumulators:
                    accumulators[height_key] = ([], [0])
                acc_data, acc_counter = accumulators[height_key]

                # Read data
                pre_scans = readToow(os.path.join(toowDir, pre['filename']))
                post_scans = readToow(os.path.join(toowDir, post['filename']))

                min_scans = min(len(pre_scans), len(post_scans))

                print(f"    深度扫描点数: {min_scans}")

                for k in range(min_scans):
                    # Convert seismicData -> 8x400 matrix
                    pre_matrix = seismic_to_matrix(pre_scans[k])
                    post_matrix = seismic_to_matrix(post_scans[k])

                    # Re-normalize to [-1, 1] (unified range)
                    pre_norm = _normalize_rowwise(pre_matrix)
                    post_norm = _normalize_rowwise(post_matrix)

                    # Fracture label: 1.0 inside the fracture segment, otherwise 0.0
                    label = 1.0 if frac_start <= k <= frac_end else 0.0

                    acc_data.append([pre_norm, post_norm, label])

                total_samples += min_scans

                # Chunked flush
                prefix = f'{lithology}_高度{height_key}'
                _maybe_flush(acc_data, outDir, prefix, acc_counter)

        total_matched_pairs += pairs_in_group

        # 4. Save the remaining data of each group
        for height_key, (acc_data, acc_counter) in accumulators.items():
            prefix = f'{lithology}_高度{height_key}'
            _flush_remainder(acc_data, outDir, prefix, acc_counter)

    print(f"\n===== 处理完成 =====")
    print(f"总匹配对: {total_matched_pairs}")
    print(f"总样本数: {total_samples}")


if __name__ == '__main__':
    main()

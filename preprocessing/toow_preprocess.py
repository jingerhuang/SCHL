
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.interpolate import interp1d
from tqdm import tqdm

# 路径
os.chdir(os.path.dirname(os.path.abspath(__file__)))
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, ".."))

from seismic.seismic_class import seismicData

# ============================================================
# 配置
# ============================================================

# 高度标签 → 压裂段位置 (1-based 索引，使用时需 -1 转为 0-based)
highDict = {
    "7.5": [40, 105]
}

# 分块落盘阈值：累积数据量超过此值时写入磁盘
CHUNK_SIZE = 100 * 10000  # 100 万个样本触发一次保存

# 目标输出维度
TARGET_RECEIVERS = 8
TARGET_TIME_POINTS = 400


# ============================================================
# 数据读取
# ============================================================

def readToow(inFile: str):
    """
    读取 TOOW 空间分隔的 txt 数据文件。
    文件格式：第 1 列为时间，后续列为各接收器波形。
    数据按时间周期性重复排列，每个周期为一个深度扫描点。

    返回:
        list[seismicData]: 每个元素代表一个深度扫描点的声波数据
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

    # 找到时间重复周期 (每个深度扫描点的时间点数)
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
# 数据转换与预处理
# ============================================================

def resize_1d_array(arr, new_x_res):
    """将一维数组插值到新的长度"""
    original_x_res = len(arr)
    x_original = np.linspace(0, 1, original_x_res)
    x_new = np.linspace(0, 1, new_x_res)
    interpolator = interp1d(x_original, arr)
    return interpolator(x_new)


def seismic_to_matrix(sd: seismicData, target_time_points: int = TARGET_TIME_POINTS,
                      target_receivers: int = TARGET_RECEIVERS):
    """
    将 seismicData 对象转换为 (target_receivers × target_time_points) 的标准化矩阵。

    步骤：
    1. 提取各接收器波形数据
    2. 利用原始时长按比例缩放至目标时间点数
    3. 插值到目标长度
    4. 全局归一化到 [-1, 1]
    """
    time_arr = np.array(sd.getTime())
    original_duration = time_arr[-1] - time_arr[0]
    target_duration = 0.0144  # 参考仿真/现场统一时长

    data_matrix = np.array(sd.getDataMatrix())  # shape: (n_receivers, n_timepoints)
    n_receivers, n_original = data_matrix.shape

    # 按比例缩放
    scaling_size = int(original_duration * target_time_points / target_duration)

    out_data = np.zeros((target_receivers, target_time_points))
    actual_receivers = min(n_receivers, target_receivers)

    for i in range(actual_receivers):
        scaling_data = resize_1d_array(data_matrix[i], scaling_size)
        if scaling_size > target_time_points:
            out_data[i, :] = scaling_data[:target_time_points]
        else:
            out_data[i, :scaling_size] = scaling_data

    # 全局归一化到 [-1, 1]
    max_val = np.max(np.abs(out_data))
    if max_val > 1e-10:
        out_data = out_data / max_val

    return out_data


def _normalize_rowwise(data: np.ndarray) -> np.ndarray:
    """以整个 8×400 矩阵的最高绝对值归一化到 [-1, 1]。

    保留通道间振幅对比关系，压前/压后各自独立归一化以保留跨域振幅差异。
    """
    max_abs = np.max(np.abs(data))
    if max_abs < 1e-10:
        return data
    return data / max_abs


# ============================================================
# 文件匹配逻辑
# ============================================================

def parse_filename(filename: str):
    """
    解析 TOOW 文件名。
    格式: 岩性_高度标签_延申标签_裂缝密度标签.txt

    返回:
        dict: {
            'filename': 原始文件名,
            'lithology': 岩性,
            'height_label': 高度标签 (str),
            'extension_label': 延申标签 (float),
            'density_label': 裂缝密度标签 (float),
        }
    """
    name = filename[:-4]  # 去掉 .txt
    parts = name.rsplit('_', 3)  # 从右边分割 3 次，因为岩性名可能含下划线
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
    判断两个文件是否可以配对。

    规则：
    - 高度标签相同，或其中一方为 "0"（通配符）
    - 一方的延申标签和裂缝密度标签均 >= 另一方
    - 至少在一个维度上严格大于（避免完全相同的情况产生双向配对）

    返回:
        (post, pre, height_key) 如果匹配成功
        None 如果不匹配
        post: 标签更大的文件 (压后)
        pre:  标签更小的文件 (压前)
        height_key: 用于查找压裂段的高度标签（优先使用非 "0" 的一方）
    """
    h_a, h_b = a['height_label'], b['height_label']

    # 高度标签检查
    if h_a != h_b and h_a != '0' and h_b != '0':
        return None  # 高度不匹配且都不是通配符

    ext_a, ext_b = a['extension_label'], b['extension_label']
    den_a, den_b = a['density_label'], b['density_label']

    # 判断谁大谁小
    if ext_a >= ext_b and den_a >= den_b and (ext_a > ext_b or den_a > den_b):
        post, pre = a, b
    elif ext_b >= ext_a and den_b >= den_a and (ext_b > ext_a or den_b > den_a):
        post, pre = b, a
    else:
        return None  # 互不支配

    # 确定实际高度标签（非 "0" 优先）
    height_key = post['height_label'] if post['height_label'] != '0' else pre['height_label']

    return post, pre, height_key


# ============================================================
# 分块落盘
# ============================================================

def _maybe_flush(accumulator: list, out_dir: str, prefix: str,
                 counter: list, max_size: int = CHUNK_SIZE):
    """累加器超限时保存到 npy 并清空"""
    if len(accumulator) > max_size:
        path = os.path.join(out_dir, f'{prefix}_{counter[0]}.npy')
        np.save(path, np.array(accumulator, dtype=object), allow_pickle=True)
        counter[0] += 1
        accumulator.clear()


def _flush_remainder(accumulator: list, out_dir: str, prefix: str, counter: list):
    """保存累加器中的剩余数据"""
    if accumulator:
        path = os.path.join(out_dir, f'{prefix}_{counter[0]}.npy')
        np.save(path, np.array(accumulator, dtype=object), allow_pickle=True)


# ============================================================
# 主流程
# ============================================================

def main():
    # 切换到脚本所在目录，确保相对路径正确
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    outDir = r'..\data\preprocess\toow'
    os.makedirs(outDir, exist_ok=True)

    toowDir = r'..\data\toow'
    files = [f for f in os.listdir(toowDir) if f.endswith('.txt')]

    if not files:
        print("错误: data\\toow 中没有找到 .txt 文件")
        return

    # 1. 解析所有文件名
    parsed_files = []
    for f in files:
        try:
            parsed_files.append(parse_filename(f))
        except ValueError as e:
            print(f"警告: {e}，跳过")

    print(f"共解析 {len(parsed_files)} 个 TOOW 文件")

    # 2. 按岩性分组
    lithology_groups = defaultdict(list)
    for pf in parsed_files:
        lithology_groups[pf['lithology']].append(pf)

    print(f"岩性分组: {list(lithology_groups.keys())}")
    for lith, group in lithology_groups.items():
        labels = [(p['height_label'], p['extension_label'], p['density_label']) for p in group]
        print(f"  {lith}: {len(group)} 个文件, 标签: {labels}")

    # 3. 对每个岩性组，找出所有匹配对并处理
    total_matched_pairs = 0
    total_samples = 0

    for lithology, group in tqdm(lithology_groups.items(), desc='处理岩性组', unit='group'):
        n = len(group)
        pairs_in_group = 0

        # 该岩性组的所有数据对共享累加器，按高度标签分组输出
        accumulators = {}  # {height_key: (data_list, counter_list)}

        for i in range(n):
            for j in range(i + 1, n):
                a, b = group[i], group[j]
                match_result = can_match(a, b)
                if match_result is None:
                    continue

                post, pre, height_key = match_result

                # 检查高度标签是否在 highDict 中
                if height_key not in highDict:
                    print(f"  警告: 高度标签 '{height_key}' 不在 highDict 中，跳过配对 "
                          f"({pre['filename']} → {post['filename']})")
                    continue

                fracture_range = highDict[height_key]
                # 转为 0-based 索引
                frac_start = fracture_range[0] - 1
                frac_end = fracture_range[1] - 1

                pairs_in_group += 1
                print(f"  匹配: {pre['filename']} (压前) → {post['filename']} (压后), "
                      f"高度={height_key}, 压裂段=[{frac_start}, {frac_end}] (0-based)")

                # 初始化该高度标签的累加器
                if height_key not in accumulators:
                    accumulators[height_key] = ([], [0])
                acc_data, acc_counter = accumulators[height_key]

                # 读取数据
                pre_scans = readToow(os.path.join(toowDir, pre['filename']))
                post_scans = readToow(os.path.join(toowDir, post['filename']))

                min_scans = min(len(pre_scans), len(post_scans))

                print(f"    深度扫描点数: {min_scans}")

                for k in range(min_scans):
                    # 转换 seismicData → 8×400 矩阵
                    pre_matrix = seismic_to_matrix(pre_scans[k])
                    post_matrix = seismic_to_matrix(post_scans[k])

                    # 二次归一化到 [-1, 1]（统一范围）
                    pre_norm = _normalize_rowwise(pre_matrix)
                    post_norm = _normalize_rowwise(post_matrix)

                    # 压裂标签：在压裂段内为 1.0，否则为 0.0
                    label = 1.0 if frac_start <= k <= frac_end else 0.0

                    acc_data.append([pre_norm, post_norm, label])

                total_samples += min_scans

                # 分块落盘
                prefix = f'{lithology}_高度{height_key}'
                _maybe_flush(acc_data, outDir, prefix, acc_counter)

        total_matched_pairs += pairs_in_group

        # 4. 保存各组剩余数据
        for height_key, (acc_data, acc_counter) in accumulators.items():
            prefix = f'{lithology}_高度{height_key}'
            _flush_remainder(acc_data, outDir, prefix, acc_counter)

    print(f"\n===== 处理完成 =====")
    print(f"总匹配对: {total_matched_pairs}")
    print(f"总样本数: {total_samples}")


if __name__ == '__main__':
    main()

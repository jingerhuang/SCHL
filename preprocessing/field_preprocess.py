import pandas as pd
import random
import numpy as np
import json
import os
import sys
from tqdm import tqdm

_HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == '__main__':
    os.chdir(_HERE)
sys.path.append(os.path.join(_HERE, ".."))
from seismic.seismic_class import seismicData


def parse_deep_config(deep_config: dict) -> dict:
    """
    解析 deep.json 配置，统一返回 per-CSV 格式。

    兼容三种格式:
    1. 最旧: {"fractures": [[start, end], ...]}  → 全局共享
    2. per-azimuth: {"fractures": {"0": [...], ...}}  → 转为全局共享
    3. per-CSV: {"fractures": {"SEG001": [...], ...}}  → 直接使用

    返回: {csv_key: [(start, end, feather), ...], ...}
          特殊键 "__all__" 表示全局共享段
    """
    fractures = deep_config.get('fractures', {})
    if not fractures:
        return {}

    # 旧格式: list of [start, end] — 全局标注
    if isinstance(fractures, list):
        segments = [(float(s[0]), float(s[1]), 1.0) for s in fractures]
        return {'__all__': segments}

    # dict 格式
    if isinstance(fractures, dict):
        # 检测是否为 per-azimuth 格式（key 为 "0"~"7"）
        az_keys = {str(i) for i in range(8)}
        is_azimuth = az_keys & set(fractures.keys())

        if is_azimuth:
            # per-azimuth 格式 → 合并为全局段
            all_segs = []
            for az_str in fractures:
                for s in fractures[az_str]:
                    if isinstance(s, (list, tuple)):
                        all_segs.append((float(s[0]), float(s[1]),
                                         float(s[2]) if len(s) > 2 else 1.0))
                    elif isinstance(s, dict):
                        all_segs.append((float(s['start']), float(s['end']),
                                         float(s.get('feather', 1.0))))
            return {'__all__': all_segs}

        # per-CSV 格式: {"SEG001": [...], ...}
        result = {}
        for csv_key, segs_raw in fractures.items():
            if csv_key.startswith('__'):
                continue
            parsed = []
            for s in segs_raw:
                if isinstance(s, (list, tuple)):
                    parsed.append((float(s[0]), float(s[1]),
                                   float(s[2]) if len(s) > 2 else 1.0))
                elif isinstance(s, dict):
                    parsed.append((float(s['start']), float(s['end']),
                                   float(s.get('feather', 1.0))))
            result[csv_key] = parsed
        return result

    return {}


def parse_usable_segments(deep_config: dict) -> dict:
    """
    解析 deep.json 中的可用段配置。

    返回: {csv_key: [(start, end), ...], ...}
          特殊键 "__all__" 表示全局可用段
    """
    usable = deep_config.get('usable_segments', {})
    if not usable:
        return {}

    if isinstance(usable, list):
        # 旧格式: 全局可用段列表
        segs = [(float(s[0]), float(s[1])) for s in usable]
        return {'__all__': segs}

    if isinstance(usable, dict):
        result = {}
        for csv_key, segs_raw in usable.items():
            if csv_key.startswith('__'):
                continue
            parsed = []
            for s in segs_raw:
                if isinstance(s, (list, tuple)):
                    parsed.append((float(s[0]), float(s[1])))
                elif isinstance(s, dict):
                    parsed.append((float(s['start']), float(s['end'])))
            result[csv_key] = parsed
        return result
    return {}


def is_in_usable_range(deep: float, usable_segs: list) -> bool:
    """
    检查深度是否在任意一个可用段范围内。
    如果 usable_segs 为空，则默认全部可用。
    """
    if not usable_segs:
        return True  # 没设可用段 → 全深度可用
    for start, end in usable_segs:
        if start - 1e-9 <= deep <= end + 1e-9:
            return True
    return False


class xtfClass:
    def __init__(self,path):
        allDatas = pd.read_csv(path)
        #第一列为深度
        self.deeplist = allDatas.iloc[:,0]
        data: pd.DataFrame = allDatas.iloc[:,1:]
        # 改变格式，每一行都变为8*400的二维矩阵，整体形成一个三维矩阵
        self.data = data.values.reshape(len(data),8,400)

    def get_data(self,index=None):
        """
        获取数据
        index:数据索引，如果为None则随机获取
        """
        if index is None:
            index = random.randint(0,len(self.data)-1)
            return self.data[index]
        else:
            return self.data[index]

    def cut(self, start, end):
        """
        切割数据
        start:开始索引
        end:结束索引
        """
        self.data = self.data[start:end]
        self.deeplist = self.deeplist[start:end]

    def deep_index(self, deep):
        """
        获取深度索引
        deep:深度
        """
        if deep < self.deeplist.iloc[0]:
            return 0
        elif deep >= self.deeplist.iloc[-1]:
            return len(self.deeplist) - 1
        else:
            index = np.searchsorted(self.deeplist, deep, side='right') - 1
            return int(index)

def extract_csv_pair_key(filename: str) -> str:
    """
    从文件名提取 CSV 配对键。
    例: '压后_SEG001.csv' → 'SEG001'
         '压后_WV23XX_1.csv' → 'WV23XX_1'
    """
    for prefix in ('压后_', '压前_'):
        if filename.startswith(prefix):
            return filename[len(prefix):].rsplit('.', 1)[0]
    return filename.rsplit('.', 1)[0]


def is_fracture_function_per_csv(segments: list):
    """
    根据 per-CSV 标注段生成压裂程度计算函数 (单值标签)。

    segments: [(start, end, feather), ...]

    返回函数: 输入深度，返回 0~1 的压裂程度 (float)
    """
    sorted_segs = sorted(segments, key=lambda x: x[0])

    def get_fracture_degree(deep):
        degree = 0.0
        for start, end, feather in sorted_segs:
            if deep < start - feather or deep > end + feather:
                continue
            if deep < start:
                val = (deep - (start - feather)) / feather
            elif deep > end:
                val = ((end + feather) - deep) / feather
            else:
                val = 1.0
            degree = max(degree, val)
        return degree

    return get_fracture_degree


def is_fracture_function_per_azimuth(per_azimuth_segments: dict):
    """
    根据 per-azimuth 标注生成压裂程度计算函数 (保留向后兼容)。

    per_azimuth_segments: {az_idx: [(start, end, feather), ...], ...}

    返回函数: 输入深度，返回 (8,) 形状的 numpy 数组，每个元素为 0~1 的压裂程度
    """
    az_funcs = []
    for az in range(8):
        segs = per_azimuth_segments.get(az, [])
        sorted_segs = sorted(segs, key=lambda x: x[0])
        az_funcs.append(sorted_segs)

    def get_fracture_degrees(deep):
        degrees = np.zeros(8, dtype=np.float32)
        for az in range(8):
            for start, end, feather in az_funcs[az]:
                if deep < start - feather or deep > end + feather:
                    continue
                if deep < start:
                    val = (deep - (start - feather)) / feather
                elif deep > end:
                    val = ((end + feather) - deep) / feather
                else:
                    val = 1.0
                degrees[az] = max(degrees[az], val)
        return degrees

    return get_fracture_degrees


def is_fracture_function(fractureList: list=[], transition_width: float=1):
    """
    生成压裂程度计算函数（旧格式，保持向后兼容）。
    fractureList: 压裂段列表 [(start, end), ...]
    transition_width: 羽化范围宽度
    返回函数: 输入深度，返回 0~1 的压裂程度值
    """
    if not fractureList:
        def no_fracture(deep):
            return 0.0
        return no_fracture

    sorted_fractures = sorted(fractureList, key=lambda x: (x[0], x[1]))

    def is_fracture(deep):
        for start, end in sorted_fractures:
            if deep < start - transition_width or deep > end + transition_width:
                continue
            if deep < start:
                return (deep - (start - transition_width)) / transition_width
            elif deep > end:
                return ((end + transition_width) - deep) / transition_width
            else:
                return 1.0
        return 0.0

    return is_fracture

OS_MAIN = '主方向'
OS_SUB = '副方向'
CHUNK_SIZE = 100 * 10000  # 100万条触发一次保存


def _normalize_rowwise(data: np.ndarray) -> np.ndarray:
    """以整个 8×400 矩阵的最高绝对值归一化到 [-1, 1]。

    保留通道间振幅对比关系，压前/压后各自独立归一化以保留跨域振幅差异。
    """
    max_abs = np.max(np.abs(data))
    if max_abs < 1e-10:
        return data
    return data / max_abs


def _maybe_flush(accumulator: list, out_dir: str, prefix: str,
                 counter: list, max_size: int = CHUNK_SIZE):
    """累加器超限时保存到 npy 并清空，counter[0] 自增"""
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

def main():
    outDir = r'..\data\preprocess\field'
    os.makedirs(outDir, exist_ok=True)

    # 获取所有目录和文件列表
    dirs = os.listdir(r'..\data\field')

    # 为每个目录单独处理并保存
    for dir in tqdm(dirs, desc='处理目录', unit='dir'):
        dir_out_data_main = []
        dir_out_data_sub = []
        dir_file_num_main = [0]
        dir_file_num_sub = [0]
        if dir.startswith('.'):
            continue

        deep_config_path = os.path.join(r'..\data\field', dir, 'deep.json')
        if not os.path.exists(deep_config_path):
            print(f"警告: {dir} 没有 deep.json，跳过")
            continue

        deepConfig = json.load(open(deep_config_path))

        # 解析 per-CSV 标注
        per_csv_segments = parse_deep_config(deepConfig)
        all_segs = per_csv_segments.get('__all__', [])
        total_segments = sum(len(v) for v in per_csv_segments.values())

        print(f"\n{'='*60}")
        print(f"目录: {dir}")
        print(f"deep.json 标注段总数: {total_segments}")
        csv_keys = [k for k in per_csv_segments if not k.startswith('__')]
        if csv_keys:
            print(f"per-CSV 标注 (共{len(csv_keys)}个配对):")
            for k in csv_keys[:5]:
                segs = per_csv_segments[k]
                seg_descs = [f"[{s[0]:.1f}-{s[1]:.1f}, f={s[2]:.1f}]" for s in segs]
                print(f"  {k}: {len(segs)}段 - {', '.join(seg_descs)}")
            if len(csv_keys) > 5:
                print(f"  ... 还有 {len(csv_keys) - 5} 个")
        elif all_segs:
            seg_descs = [f"[{s[0]:.1f}-{s[1]:.1f}, f={s[2]:.1f}]" for s in all_segs]
            print(f"全局标注: {len(all_segs)}段 - {', '.join(seg_descs)}")

        files = os.listdir(os.path.join(r'..\data\field', dir))
        for file in tqdm(files, desc=f'处理文件 ({dir})', unit='file', leave=False):
            # 跳过以.开头的隐藏文件
            if file.startswith('.'):
                continue
            # 判断是否为主方向(XX)
            is_xx = ("xx" in file.lower())
            if file.endswith('.csv') and file.startswith('压后') and not file.startswith('.'):
                pair_key = extract_csv_pair_key(file)
                YQ_Data = xtfClass(os.path.join(r'..\data\field', dir, '压前' + file[2:]))
                YH_Data = xtfClass(os.path.join(r'..\data\field', dir, file))
                com_start = max(YQ_Data.deeplist.iloc[0], YH_Data.deeplist.iloc[0])
                com_end = min(YQ_Data.deeplist.iloc[-1], YH_Data.deeplist.iloc[-1])
                
                print(f"\n  --- 文件: {file} ---")
                print(f"  压前数据深度范围: [{YQ_Data.deeplist.iloc[0]:.3f}, {YQ_Data.deeplist.iloc[-1]:.3f}] (共{len(YQ_Data.deeplist)}个深度点)")
                print(f"  压后数据深度范围: [{YH_Data.deeplist.iloc[0]:.3f}, {YH_Data.deeplist.iloc[-1]:.3f}] (共{len(YH_Data.deeplist)}个深度点)")
                print(f"  重叠深度范围: [{com_start:.3f}, {com_end:.3f}]")
                
                # 检查是否有重叠范围
                if com_start >= com_end:
                    print(f"警告: {file} 压前压后数据无重叠深度范围，跳过")
                    continue
                
                YQ_Data.cut(YQ_Data.deep_index(com_start), YQ_Data.deep_index(com_end) + 1)
                YH_Data.cut(YH_Data.deep_index(com_start), YH_Data.deep_index(com_end) + 1)
                
                # 使用两者中较小的长度，确保不会越界
                min_len = min(len(YQ_Data.data), len(YH_Data.data))
                if min_len == 0:
                    print(f"警告: {file} 切割后数据为空，跳过")
                    continue
                
                # 查找该 CSV 配对的标注段
                csv_segments = per_csv_segments.get(pair_key, [])
                if not csv_segments and all_segs:
                    csv_segments = all_segs  # 回退到全局段
                get_fracture_degree = is_fracture_function_per_csv(csv_segments)

                # 查找该 CSV 配对的可用段
                per_csv_usable = parse_usable_segments(deepConfig)
                all_usable = per_csv_usable.get('__all__', [])
                csv_usable = per_csv_usable.get(pair_key, [])
                if not csv_usable and all_usable:
                    csv_usable = all_usable  # 回退到全局可用段
                usable_segs_for_check = csv_usable  # 传给 is_in_usable_range

                if csv_segments:
                    print(f"  配对键: {pair_key} → {len(csv_segments)}个标注段", end="")
                if csv_usable:
                    print(f" | 可用段: {len(csv_usable)}个, "
                          f"[{', '.join(f'{s[0]:.1f}-{s[1]:.1f}' for s in csv_usable[:3])}"
                          f"{'...' if len(csv_usable) > 3 else ''}]", end="")
                if csv_segments or csv_usable:
                    print()

                skipped_unusable = 0      # 因不可用段跳过的数据点数

                if is_xx:
                    # 主方向(XX): 计算压裂标签，存储 [压前数据, 压后数据, 压裂标签]
                    fracture_depths = []      # degree==1.0 (核心区)
                    feather_depths = []       # 0<degree<1.0 (羽化区)
                    non_fracture_depths = []  # degree==0.0 (非压裂区)
                    for i in tqdm(range(min_len), desc=f'处理数据 ({file})', unit='sample', leave=False):
                        deep = YQ_Data.deeplist.iloc[i]

                        # 可用段过滤: 设了可用段则必须在范围内
                        if not is_in_usable_range(deep, usable_segs_for_check):
                            skipped_unusable += 1
                            continue

                        # 计算 per-CSV 压裂程度 (单值)
                        aggregated_label = get_fracture_degree(deep)

                        if aggregated_label == 1.0:
                            fracture_depths.append(deep)
                        elif aggregated_label == 0.0:
                            non_fracture_depths.append(deep)
                        else:
                            feather_depths.append(deep)

                        yq_normalized = _normalize_rowwise(YQ_Data.data[i])
                        yh_normalized = _normalize_rowwise(YH_Data.data[i])
                        dir_out_data_main.append([yq_normalized, yh_normalized, aggregated_label])

                    # 打印三类标签的深度信息和统计
                    total = len(fracture_depths) + len(feather_depths) + len(non_fracture_depths)
                    if total == 0:
                        continue
                    print(f"  主方向-压裂段(degree=1.0): {len(fracture_depths)}个点 ({100*len(fracture_depths)/total:.1f}%)", end="")
                    if fracture_depths:
                        print(f", 深度范围: [{min(fracture_depths):.3f}, {max(fracture_depths):.3f}]")
                    else:
                        print()
                    print(f"  主方向-羽化段(0<degree<1): {len(feather_depths)}个点 ({100*len(feather_depths)/total:.1f}%)", end="")
                    if feather_depths:
                        print(f", 深度范围: [{min(feather_depths):.3f}, {max(feather_depths):.3f}]")
                    else:
                        print()
                    print(f"  主方向-非压裂段(degree=0.0): {len(non_fracture_depths)}个点 ({100*len(non_fracture_depths)/total:.1f}%)", end="")
                    if non_fracture_depths:
                        print(f", 深度范围: [{min(non_fracture_depths):.3f}, {max(non_fracture_depths):.3f}]")
                    else:
                        print()
                else:
                    # 副方向: 不计算标签，仅存储 [压前数据, 压后数据]
                    sample_count = 0
                    for i in tqdm(range(min_len), desc=f'处理数据 ({file})', unit='sample', leave=False):
                        deep = YQ_Data.deeplist.iloc[i]

                        # 可用段过滤: 设了可用段则必须在范围内
                        if not is_in_usable_range(deep, usable_segs_for_check):
                            skipped_unusable += 1
                            continue

                        sample_count += 1

                        yq_normalized = _normalize_rowwise(YQ_Data.data[i])
                        yh_normalized = _normalize_rowwise(YH_Data.data[i])
                        dir_out_data_sub.append([yq_normalized, yh_normalized])

                    print(f"  副方向-有效数据: {sample_count}个点")

                if skipped_unusable:
                    print(f"  跳过不可用段: {skipped_unusable}个点")

            _maybe_flush(dir_out_data_main, outDir, f'{dir}_{OS_MAIN}', dir_file_num_main)
            _maybe_flush(dir_out_data_sub, outDir, f'{dir}_{OS_SUB}', dir_file_num_sub)
        # 保存剩余数据
        _flush_remainder(dir_out_data_main, outDir, f'{dir}_{OS_MAIN}', dir_file_num_main)
        _flush_remainder(dir_out_data_sub, outDir, f'{dir}_{OS_SUB}', dir_file_num_sub)
if __name__ == '__main__':
    # xtf = xtfClass(r'..\data\field\X1\压后_SEG001.csv')
    # data = xtf.get_data()
    # sd = seismicData()
    # sd.setTime(np.linspace(0,0.0144,400))
    # for i in range(8):
    #     sd.setData(data[i], i)
    # sd.standardizing()    
    # sd.show(haveamp=False)
    main()

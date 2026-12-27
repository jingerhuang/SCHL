"""
数据集模块 — 支持有标签/无标签数据加载，按域（.npy 文件）组织。
每个 .npy 文件视为一个域（一口井或一种岩性+流体组合）。
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional

# ---------- 仿真数据岩石类型 (用于区分仿真 vs 现场) ----------
SIMULATION_ROCK_TYPES = {
    '泥岩', '煤岩', '玄武岩', '白云岩', '砂岩',
    '石灰岩', '石英砂', '页岩', '灰岩', '砾岩',
}


def _is_simulation_file(filename: str) -> bool:
    """通过文件名判断是否为仿真数据: 岩性_流体.npy 格式。"""
    name = os.path.splitext(os.path.basename(filename))[0]
    for rock in SIMULATION_ROCK_TYPES:
        if name.startswith(rock + '_'):
            return True
    return False


def _load_npy_file(file_path: str) -> Tuple[np.ndarray, bool]:
    """
    加载单个 .npy 文件，自动检测是否有标签。

    Returns:
        data: 原始 numpy 数组
        has_label: True 表示第3列为标签
    """
    data = np.load(file_path, allow_pickle=True)
    # 检测格式: (N,3) object array 有标签  vs  (N,2,8,400) dense 无标签
    if data.ndim == 1 or data.dtype == object:
        # object array 格式
        sample0 = data[0]
        has_label = len(sample0) >= 3
    elif data.ndim >= 3 and data.shape[1] == 2:
        # dense 数组格式 (N, 2, 8, 400) — 无标签
        has_label = False
    else:
        has_label = False
    return data, has_label


class LabeledDataset(Dataset):
    """
    有标签数据集。

    每个样本: (pre(8,400), post(8,400), label(float), domain_id(int))
    按文件加载，文件内样本保留顺序（供按井平滑时使用）。
    """
    def __init__(self, data_dir: str, domain_name_map: Dict[str, int]):
        self.samples: List[Tuple[np.ndarray, np.ndarray, float, int]] = []
        self.file_sample_ranges: Dict[int, Tuple[int, int]] = {}  # domain_id -> (start, end)

        files = sorted([f for f in os.listdir(data_dir) if f.endswith('.npy')])
        if not files:
            raise FileNotFoundError(f"在 {data_dir} 中未找到 .npy 文件")

        for fname in files:
            fpath = os.path.join(data_dir, fname)
            data, has_label = _load_npy_file(fpath)
            if not has_label:
                continue  # 跳过无标签文件

            domain_name = os.path.splitext(fname)[0]
            if domain_name not in domain_name_map:
                domain_name_map[domain_name] = len(domain_name_map)
            domain_id = domain_name_map[domain_name]

            start_idx = len(self.samples)
            for item in data:
                pre = np.asarray(item[0], dtype=np.float32)
                post = np.asarray(item[1], dtype=np.float32)
                label = float(item[2])
                self.samples.append((pre, post, label, domain_id))

            end_idx = len(self.samples)
            self.file_sample_ranges[domain_id] = (start_idx, end_idx)

    def get_domain_sample_indices(self, domain_id: int) -> List[int]:
        """返回指定域内的样本索引列表（保持文件内顺序，供平滑损失使用）。"""
        start, end = self.file_sample_ranges[domain_id]
        return list(range(start, end))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        pre, post, label, domain_id = self.samples[idx]
        return (
            torch.from_numpy(pre).float(),
            torch.from_numpy(post).float(),
            torch.tensor(label, dtype=torch.float32),
            domain_id,
        )


class UnlabeledDataset(Dataset):
    """
    无标签数据集。

    每个样本: (pre(8,400), post(8,400), domain_id(int))
    支持两种存储格式:
      - object array (N,2) 每项 [pre, post]
      - dense array (N, 2, 8, 400)
    """
    def __init__(self, data_dir: str, domain_name_map: Dict[str, int]):
        self.samples: List[Tuple[np.ndarray, np.ndarray, int]] = []

        files = sorted([f for f in os.listdir(data_dir) if f.endswith('.npy')])
        if not files:
            raise FileNotFoundError(f"在 {data_dir} 中未找到 .npy 文件")

        for fname in files:
            fpath = os.path.join(data_dir, fname)
            data, has_label = _load_npy_file(fpath)

            domain_name = os.path.splitext(fname)[0]
            if domain_name not in domain_name_map:
                domain_name_map[domain_name] = len(domain_name_map)
            domain_id = domain_name_map[domain_name]

            if has_label and data.dtype == object:
                # object array 格式有标签 — 忽略标签，只取 pre/post
                for item in data:
                    pre = np.asarray(item[0], dtype=np.float32)
                    post = np.asarray(item[1], dtype=np.float32)
                    self.samples.append((pre, post, domain_id))
            elif data.ndim >= 3 and data.shape[1] == 2:
                # dense 格式 (N, 2, 8, 400)
                for i in range(len(data)):
                    pre = np.asarray(data[i, 0], dtype=np.float32)
                    post = np.asarray(data[i, 1], dtype=np.float32)
                    self.samples.append((pre, post, domain_id))
            elif data.dtype == object:
                # object array 无标签格式 (N,2)
                for item in data:
                    pre = np.asarray(item[0], dtype=np.float32)
                    post = np.asarray(item[1], dtype=np.float32)
                    self.samples.append((pre, post, domain_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        pre, post, domain_id = self.samples[idx]
        return (
            torch.from_numpy(pre).float(),
            torch.from_numpy(post).float(),
            domain_id,
        )


def concat_collate(batch: List[Tuple]) -> Tuple[torch.Tensor, ...]:
    """
    Collate 函数: 将 (pre, post, ...) 拼接为 (B, 16, 400) 输入格式。
    自动处理有标签 (4元素) 和无标签 (3元素) 两种 batch。
    """
    if len(batch[0]) == 4:
        # labeled: (pre, post, label, domain_id)
        pre_list, post_list, label_list, domain_list = zip(*batch)
        labels = torch.stack(label_list)
    else:
        # unlabeled: (pre, post, domain_id)
        pre_list, post_list, domain_list = zip(*batch)
        labels = None

    pre_batch = torch.stack(pre_list)   # (B, 8, 400)
    post_batch = torch.stack(post_list) # (B, 8, 400)
    x = torch.cat([pre_batch, post_batch], dim=1)  # (B, 16, 400)
    domains = torch.tensor(domain_list, dtype=torch.long)

    if labels is not None:
        return x, labels, domains
    return x, domains


def create_dataloaders(config) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int], 'LabeledDataset']:
    """
    根据配置创建 DataLoader 三元组: (labeled_loader, unlabeled_loader, val_loader)。

    Returns:
        labeled_loader, unlabeled_loader, val_loader, domain_name_map, labeled_dataset
    """
    train_dir = os.path.join(config.data_root, config.train_dir)
    no_label_dir = os.path.join(config.data_root, config.no_label_dir)
    val_dir = os.path.join(config.data_root, config.val_dir)

    domain_name_map: Dict[str, int] = {}

    # 有标签训练集
    labeled_dataset = LabeledDataset(train_dir, domain_name_map)

    # 无标签训练集
    unlabeled_dataset = UnlabeledDataset(no_label_dir, domain_name_map)

    # 验证集 (有标签格式)
    val_dataset = LabeledDataset(val_dir, domain_name_map)

    # 更新配置中的域数量
    config.num_domains = len(domain_name_map)
    config.domain_name_map = domain_name_map

    labeled_loader = DataLoader(
        labeled_dataset,
        batch_size=config.batch_size_labeled,
        shuffle=True,
        collate_fn=concat_collate,
        num_workers=0,
        pin_memory=True,
    )

    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=config.batch_size_unlabeled,
        shuffle=True,
        collate_fn=concat_collate,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size_labeled,
        shuffle=False,
        collate_fn=concat_collate,
        num_workers=0,
        pin_memory=True,
    )

    return labeled_loader, unlabeled_loader, val_loader, domain_name_map, labeled_dataset


# ═══════════════════════════════════════════════════════════════════
#  GPU 预加载 — 消除 CPU 数据加载瓶颈
# ═══════════════════════════════════════════════════════════════════

def _load_dir_to_tensors(data_dir: str, domain_name_map: Dict[str, int],
                         device: torch.device, require_label: bool):
    """
    加载一个目录下所有 .npy 文件，转为 GPU 张量列表。

    Returns:
        x_list:     [(N_i, 16, 400), ...]  concat[pre,post] 的 GPU 张量
        y_list:     [(N_i,), ...]  标签 (仅 require_label=True)
        d_list:     [(N_i,), ...]  domain_id (GPU long tensor)
        is_sim_list: [(N_i,), ...]  is_simulation 布尔标记 (GPU bool tensor)
        source_list: [str, ...]     每样本的井名/文件名 (展平的列表)
    """
    x_list, y_list, d_list, is_sim_list, source_list = [], [], [], [], []
    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.npy')])

    for fname in files:
        fpath = os.path.join(data_dir, fname)
        data, has_label = _load_npy_file(fpath)

        domain_name = os.path.splitext(fname)[0]
        if domain_name not in domain_name_map:
            domain_name_map[domain_name] = len(domain_name_map)
        domain_id = domain_name_map[domain_name]

        n_samples = len(data)
        if n_samples == 0:
            continue

        # 预分配 numpy 数组 (在 CPU 上批量构建, 一次性转为 GPU tensor)
        x_np = np.empty((n_samples, 16, 400), dtype=np.float32)
        y_np = np.zeros(n_samples, dtype=np.float32) if require_label and has_label else None

        # 判断数据格式: object array vs dense array
        if data.dtype == object:
            for i, item in enumerate(data):
                pre = np.asarray(item[0], dtype=np.float32)
                post = np.asarray(item[1], dtype=np.float32)
                x_np[i, :8, :] = pre
                x_np[i, 8:, :] = post
                if y_np is not None and has_label:
                    y_np[i] = float(item[2])
        else:
            # dense 格式 (N, 2, 8, 400) 或类似
            if data.ndim >= 3 and data.shape[1] == 2:
                x_np[:, :8, :] = data[:, 0, :, :].astype(np.float32)
                x_np[:, 8:, :] = data[:, 1, :, :].astype(np.float32)
            else:
                # fallback: 逐样本
                for i in range(n_samples):
                    pre = np.asarray(data[i][0], dtype=np.float32)
                    post = np.asarray(data[i][1], dtype=np.float32)
                    x_np[i, :8, :] = pre
                    x_np[i, 8:, :] = post

        # 仿真检测
        is_sim = _is_simulation_file(fname)

        # 一次性转到 GPU
        x_list.append(torch.from_numpy(x_np).to(device))
        if y_np is not None:
            y_list.append(torch.from_numpy(y_np).to(device))
        d_list.append(torch.full((n_samples,), domain_id, dtype=torch.long, device=device))
        is_sim_list.append(torch.full((n_samples,), is_sim, dtype=torch.bool, device=device))
        source_list.extend([domain_name] * n_samples)

    return x_list, y_list, d_list, is_sim_list, source_list


def preload_all_data_to_gpu(config) -> dict:
    """
    一次性加载所有数据到 GPU 显存，消除 per-batch CPU I/O 瓶颈。

    显存占用估算 (fp32):
      - 总样本 ~30,515 × 16 × 400 × 4B ≈ 745 MB
      - 标签 + domain_id ≈ 几 MB
      - 合计约 750 MB 左右

    Returns:
        {
            'x_train':     (N_labeled, 16, 400)  GPU tensor
            'y_train':     (N_labeled,)           GPU tensor
            'd_train':     (N_labeled,)           GPU tensor
            'x_unlabeled': (N_unlabeled, 16, 400) GPU tensor
            'd_unlabeled': (N_unlabeled,)         GPU tensor
            'x_val':       (N_val, 16, 400)       GPU tensor
            'y_val':       (N_val,)               GPU tensor
            'd_val':       (N_val,)               GPU tensor
            'domain_map':  {name: id}
            'labeled_dataset': LabeledDataset (保留文件级范围信息, 供 smoothness_loss 按域分组)
        }
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dir = os.path.join(config.data_root, config.train_dir)
    no_label_dir = os.path.join(config.data_root, config.no_label_dir)
    val_dir = os.path.join(config.data_root, config.val_dir)

    domain_name_map: Dict[str, int] = {}

    # 加载有标签训练数据
    x_train_list, y_train_list, d_train_list, is_train_list, s_train_list = _load_dir_to_tensors(
        train_dir, domain_name_map, device, require_label=True)

    # 加载无标签数据
    x_unlabeled_list, _, d_unlabeled_list, is_unlabeled_list, s_unlabeled_list = _load_dir_to_tensors(
        no_label_dir, domain_name_map, device, require_label=False)

    # 加载验证数据
    x_val_list, y_val_list, d_val_list, _, _ = _load_dir_to_tensors(
        val_dir, domain_name_map, device, require_label=True)

    # 更新配置
    config.num_domains = len(domain_name_map)
    config.domain_name_map = domain_name_map

    # 拼接为单个大 tensor (跨文件拼接, 保留文件内顺序)
    gpu_data = {
        'x_train':     torch.cat(x_train_list, dim=0),
        'y_train':     torch.cat(y_train_list, dim=0),
        'd_train':     torch.cat(d_train_list, dim=0),
        'i_train':     torch.cat(is_train_list, dim=0),      # is_simulation 标记
        's_train':     s_train_list,                          # 每样本的井名/文件名
        'x_unlabeled': torch.cat(x_unlabeled_list, dim=0),
        'd_unlabeled': torch.cat(d_unlabeled_list, dim=0),
        'i_unlabeled': torch.cat(is_unlabeled_list, dim=0),
        's_unlabeled': s_unlabeled_list,
        'x_val':       torch.cat(x_val_list, dim=0),
        'y_val':       torch.cat(y_val_list, dim=0),
        'd_val':       torch.cat(d_val_list, dim=0),
        'domain_map':  domain_name_map,
    }

    # 统计
    total_mb = sum(
        t.element_size() * t.numel()
        for k, t in gpu_data.items() if isinstance(t, torch.Tensor)
    ) / 1024 / 1024

    return gpu_data, total_mb


def _gpu_labeled_batch(gpu_data: dict, batch_size: int,
                       weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, ...]:
    """
    从 GPU 预加载数据中采样有标签 batch。

    若提供 weights，使用 torch.multinomial 进行加权采样 (支持数据平衡);
    否则使用均匀随机采样 (向后兼容)。
    """
    n = gpu_data['x_train'].shape[0]
    device = gpu_data['x_train'].device

    if weights is not None:
        # 加权采样: torch.multinomial (有放回)
        weights_gpu = weights.to(device)
        idx = torch.multinomial(weights_gpu, batch_size, replacement=True)
    else:
        # 均匀采样: randperm
        idx = torch.randperm(n, device=device)[:batch_size]

    return (
        gpu_data['x_train'][idx],
        gpu_data['y_train'][idx],
        gpu_data['d_train'][idx],
    )


def _gpu_unlabeled_batch(gpu_data: dict, batch_size: int) -> Tuple[torch.Tensor, ...]:
    """从 GPU 预加载数据中随机采样无标签 batch。"""
    n = gpu_data['x_unlabeled'].shape[0]
    device = gpu_data['x_unlabeled'].device
    idx = torch.randint(0, n, (batch_size,), device=device)
    return (
        gpu_data['x_unlabeled'][idx],
        gpu_data['d_unlabeled'][idx],
    )

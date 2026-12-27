"""
Dataset module — supports labeled/unlabeled data loading, organized by domain (.npy files).
Each .npy file is treated as one domain (one well or one lithology+fluid combination).
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional

# ---------- Simulation data rock types (used to distinguish simulation vs field) ----------
SIMULATION_ROCK_TYPES = {
    '泥岩', '煤岩', '玄武岩', '白云岩', '砂岩',
    '石灰岩', '石英砂', '页岩', '灰岩', '砾岩',
}


def _is_simulation_file(filename: str) -> bool:
    """Determine whether a file is simulation data from its filename: lithology_fluid.npy format."""
    name = os.path.splitext(os.path.basename(filename))[0]
    for rock in SIMULATION_ROCK_TYPES:
        if name.startswith(rock + '_'):
            return True
    return False


def _load_npy_file(file_path: str) -> Tuple[np.ndarray, bool]:
    """
    Load a single .npy file and automatically detect whether it is labeled.

    Returns:
        data: raw numpy array
        has_label: True means the 3rd column is the label
    """
    data = np.load(file_path, allow_pickle=True)
    # Detect format: (N,3) object array with labels vs (N,2,8,400) dense unlabeled
    if data.ndim == 1 or data.dtype == object:
        # object array format
        sample0 = data[0]
        has_label = len(sample0) >= 3
    elif data.ndim >= 3 and data.shape[1] == 2:
        # dense array format (N, 2, 8, 400) — unlabeled
        has_label = False
    else:
        has_label = False
    return data, has_label


class LabeledDataset(Dataset):
    """
    Labeled dataset.

    Each sample: (pre(8,400), post(8,400), label(float), domain_id(int))
    Loaded file by file; samples within a file retain their order (used for per-well smoothing).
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
                continue  # Skip unlabeled files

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
        """Return the list of sample indices in the specified domain (preserving file order, for smoothness loss)."""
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
    Unlabeled dataset.

    Each sample: (pre(8,400), post(8,400), domain_id(int))
    Supports two storage formats:
      - object array (N,2), each item [pre, post]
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
                # object array format with labels — ignore labels, take only pre/post
                for item in data:
                    pre = np.asarray(item[0], dtype=np.float32)
                    post = np.asarray(item[1], dtype=np.float32)
                    self.samples.append((pre, post, domain_id))
            elif data.ndim >= 3 and data.shape[1] == 2:
                # dense format (N, 2, 8, 400)
                for i in range(len(data)):
                    pre = np.asarray(data[i, 0], dtype=np.float32)
                    post = np.asarray(data[i, 1], dtype=np.float32)
                    self.samples.append((pre, post, domain_id))
            elif data.dtype == object:
                # object array unlabeled format (N,2)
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
    Collate function: concatenate (pre, post, ...) into the (B, 16, 400) input format.
    Automatically handles both labeled (4-element) and unlabeled (3-element) batches.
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
    Create the DataLoader triple from the configuration: (labeled_loader, unlabeled_loader, val_loader).

    Returns:
        labeled_loader, unlabeled_loader, val_loader, domain_name_map, labeled_dataset
    """
    train_dir = os.path.join(config.data_root, config.train_dir)
    no_label_dir = os.path.join(config.data_root, config.no_label_dir)
    val_dir = os.path.join(config.data_root, config.val_dir)

    domain_name_map: Dict[str, int] = {}

    # Labeled training set
    labeled_dataset = LabeledDataset(train_dir, domain_name_map)

    # Unlabeled training set
    unlabeled_dataset = UnlabeledDataset(no_label_dir, domain_name_map)

    # Validation set (labeled format)
    val_dataset = LabeledDataset(val_dir, domain_name_map)

    # Update the number of domains in the configuration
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
#  GPU preloading — eliminates the CPU data-loading bottleneck
# ═══════════════════════════════════════════════════════════════════

def _load_dir_to_tensors(data_dir: str, domain_name_map: Dict[str, int],
                         device: torch.device, require_label: bool):
    """
    Load all .npy files in a directory and convert them into lists of GPU tensors.

    Returns:
        x_list:     [(N_i, 16, 400), ...]  GPU tensors of concat[pre,post]
        y_list:     [(N_i,), ...]  labels (only when require_label=True)
        d_list:     [(N_i,), ...]  domain_id (GPU long tensor)
        is_sim_list: [(N_i,), ...]  is_simulation boolean flags (GPU bool tensor)
        source_list: [str, ...]     well name/filename per sample (flattened list)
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

        # Preallocate numpy arrays (build in bulk on CPU, transfer to GPU tensor in one go)
        x_np = np.empty((n_samples, 16, 400), dtype=np.float32)
        y_np = np.zeros(n_samples, dtype=np.float32) if require_label and has_label else None

        # Detect data format: object array vs dense array
        if data.dtype == object:
            for i, item in enumerate(data):
                pre = np.asarray(item[0], dtype=np.float32)
                post = np.asarray(item[1], dtype=np.float32)
                x_np[i, :8, :] = pre
                x_np[i, 8:, :] = post
                if y_np is not None and has_label:
                    y_np[i] = float(item[2])
        else:
            # dense format (N, 2, 8, 400) or similar
            if data.ndim >= 3 and data.shape[1] == 2:
                x_np[:, :8, :] = data[:, 0, :, :].astype(np.float32)
                x_np[:, 8:, :] = data[:, 1, :, :].astype(np.float32)
            else:
                # fallback: sample by sample
                for i in range(n_samples):
                    pre = np.asarray(data[i][0], dtype=np.float32)
                    post = np.asarray(data[i][1], dtype=np.float32)
                    x_np[i, :8, :] = pre
                    x_np[i, 8:, :] = post

        # Simulation detection
        is_sim = _is_simulation_file(fname)

        # Transfer to GPU in one go
        x_list.append(torch.from_numpy(x_np).to(device))
        if y_np is not None:
            y_list.append(torch.from_numpy(y_np).to(device))
        d_list.append(torch.full((n_samples,), domain_id, dtype=torch.long, device=device))
        is_sim_list.append(torch.full((n_samples,), is_sim, dtype=torch.bool, device=device))
        source_list.extend([domain_name] * n_samples)

    return x_list, y_list, d_list, is_sim_list, source_list


def preload_all_data_to_gpu(config) -> dict:
    """
    Load all data into GPU memory at once, eliminating the per-batch CPU I/O bottleneck.

    Memory usage estimate (fp32):
      - Total samples ~30,515 × 16 × 400 × 4B ≈ 745 MB
      - Labels + domain_id ≈ a few MB
      - About 750 MB in total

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
            'labeled_dataset': LabeledDataset (retains file-level range info for grouping by domain in smoothness_loss)
        }
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dir = os.path.join(config.data_root, config.train_dir)
    no_label_dir = os.path.join(config.data_root, config.no_label_dir)
    val_dir = os.path.join(config.data_root, config.val_dir)

    domain_name_map: Dict[str, int] = {}

    # Load labeled training data
    x_train_list, y_train_list, d_train_list, is_train_list, s_train_list = _load_dir_to_tensors(
        train_dir, domain_name_map, device, require_label=True)

    # Load unlabeled data
    x_unlabeled_list, _, d_unlabeled_list, is_unlabeled_list, s_unlabeled_list = _load_dir_to_tensors(
        no_label_dir, domain_name_map, device, require_label=False)

    # Load validation data
    x_val_list, y_val_list, d_val_list, _, _ = _load_dir_to_tensors(
        val_dir, domain_name_map, device, require_label=True)

    # Update configuration
    config.num_domains = len(domain_name_map)
    config.domain_name_map = domain_name_map

    # Concatenate into single large tensors (across files, preserving order within each file)
    gpu_data = {
        'x_train':     torch.cat(x_train_list, dim=0),
        'y_train':     torch.cat(y_train_list, dim=0),
        'd_train':     torch.cat(d_train_list, dim=0),
        'i_train':     torch.cat(is_train_list, dim=0),      # is_simulation flags
        's_train':     s_train_list,                          # well name/filename per sample
        'x_unlabeled': torch.cat(x_unlabeled_list, dim=0),
        'd_unlabeled': torch.cat(d_unlabeled_list, dim=0),
        'i_unlabeled': torch.cat(is_unlabeled_list, dim=0),
        's_unlabeled': s_unlabeled_list,
        'x_val':       torch.cat(x_val_list, dim=0),
        'y_val':       torch.cat(y_val_list, dim=0),
        'd_val':       torch.cat(d_val_list, dim=0),
        'domain_map':  domain_name_map,
    }

    # Statistics
    total_mb = sum(
        t.element_size() * t.numel()
        for k, t in gpu_data.items() if isinstance(t, torch.Tensor)
    ) / 1024 / 1024

    return gpu_data, total_mb


def _gpu_labeled_batch(gpu_data: dict, batch_size: int,
                       weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, ...]:
    """
    Sample a labeled batch from GPU-preloaded data.

    If weights are provided, use torch.multinomial for weighted sampling (supports data balancing);
    otherwise use uniform random sampling (backward compatible).
    """
    n = gpu_data['x_train'].shape[0]
    device = gpu_data['x_train'].device

    if weights is not None:
        # Weighted sampling: torch.multinomial (with replacement)
        weights_gpu = weights.to(device)
        idx = torch.multinomial(weights_gpu, batch_size, replacement=True)
    else:
        # Uniform sampling: randperm
        idx = torch.randperm(n, device=device)[:batch_size]

    return (
        gpu_data['x_train'][idx],
        gpu_data['y_train'][idx],
        gpu_data['d_train'][idx],
    )


def _gpu_unlabeled_batch(gpu_data: dict, batch_size: int) -> Tuple[torch.Tensor, ...]:
    """Randomly sample an unlabeled batch from GPU-preloaded data."""
    n = gpu_data['x_unlabeled'].shape[0]
    device = gpu_data['x_unlabeled'].device
    idx = torch.randint(0, n, (batch_size,), device=device)
    return (
        gpu_data['x_unlabeled'][idx],
        gpu_data['d_unlabeled'][idx],
    )

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
from well_alias import alias as _alias, build_alias  # noqa: E402
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # Fix minus sign rendering


def load_npy(file_path):
    """
    Load a preprocessed .npy data file.
    Each item format: [yq_data(8,400), yh_data(8,400), fracture_degree(float)]
    
    Returns
    -------
    pre_list : list of np.ndarray  (data before fracturing)
    post_list : list of np.ndarray (data after fracturing)
    labels : np.ndarray            (fracturing degree label, 0~1)
    """
    data = np.load(file_path, allow_pickle=True)
    pre_list = [item[0] for item in data]
    post_list = [item[1] for item in data]
    labels = np.array([item[2] for item in data], dtype=np.float64)
    return pre_list, post_list, labels


def default_showFun(pre, post):
    """Default feature function: compute the post-minus-pre difference curve of channel 1"""
    out = post[1, :] - pre[1, :]
    z_v=0.2
    out = np.where(out < z_v, z_v, out)
    out = np.where(out > 0.7, z_v, out)
    return list(out)


def _is_scalar(val):
    """Check whether the showFun return value is a scalar (single float)"""
    if isinstance(val, (int, float, np.integer, np.floating)):
        return True
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return True
    return False


def _compute_show_values(pre_list, post_list, showFun):
    """Compute showFun values for all samples"""
    show_vals = []
    for i in range(len(pre_list)):
        show_vals.append(showFun(pre_list[i], post_list[i]))
    return show_vals


def _plot_scalar(show_vals, labels, fname, total_samples, save_path):
    """Scalar mode: accumulate showFun values into a curve, with the label curve on the right"""
    vals = np.array(show_vals, dtype=np.float64)
    n = len(vals)
    x = np.arange(n)

    fig, (ax_feat, ax_label) = plt.subplots(
        1, 2, figsize=(16, 5),
        gridspec_kw={'width_ratios': [5, 1], 'wspace': 0.05})
    disp = _alias(fname, build_alias([fname]))   # Confidential: anonymize well names in the figure
    fig.suptitle(f'{disp}  —  标量特征曲线 + 标签  (共{total_samples}条)',
                 fontsize=14, fontweight='bold')

    # Left: showFun feature curve
    ax_feat.plot(x, vals, linewidth=0.5, color='steelblue')
    ax_feat.set_xlabel('样本序号')
    ax_feat.set_ylabel('showFun 特征值')
    ax_feat.set_title('特征曲线')
    ax_feat.grid(True, alpha=0.3)
    # Hide right ticks; share the y-axis direction with the label plot
    ax_feat.tick_params(right=False)

    # Right: label curve (shares the sample axis with the left plot, shown horizontally)
    ax_label.plot(labels, x, linewidth=0.5, color='firebrick')
    ax_label.set_ylim(ax_feat.get_ylim())
    ax_label.set_xlabel('标签值')
    ax_label.set_title('标签')
    ax_label.set_yticklabels([])
    ax_label.set_xlim(-0.05, 1.05)
    ax_label.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _plot_matrix(show_vals, labels, fname, total_samples, max_samples,
                 save_path):
    """List mode: accumulate showFun values into a matrix heatmap, with the label curve on the right"""
    # Stack into a matrix (samples, feature_len)
    matrix = np.array([np.array(v, dtype=np.float64) for v in show_vals])
    n_samples, n_features = matrix.shape

    fig, (ax_heat, ax_label) = plt.subplots(
        1, 2, figsize=(14, max(6, n_samples * 0.02)),
        gridspec_kw={'width_ratios': [10, 1], 'wspace': 0.05})
    fig.suptitle(
        f'{_alias(fname, build_alias([fname]))}  —  特征矩阵 + 标签  '
        f'(显示{max_samples}/{total_samples}条, 特征长度={n_features})',
        fontsize=14, fontweight='bold')

    # Left: matrix heatmap (y-axis = sample index, x-axis = feature index)
    im = ax_heat.imshow(matrix, aspect='auto', cmap='seismic',
                        interpolation='nearest',
                        extent=[0, n_features, n_samples, 0])
    ax_heat.set_xlabel('特征序号')
    ax_heat.set_ylabel('样本序号')
    ax_heat.set_title('showFun 矩阵')
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.02, pad=0.01)
    cbar.set_label('特征值')

    # Right: label curve (vertical, shares the y-axis with the heatmap)
    y = np.arange(n_samples)
    ax_label.plot(labels, y, linewidth=0.6, color='firebrick')
    ax_label.set_ylim(n_samples, 0)  # Match imshow: 0 at the top
    ax_label.set_xlim(-0.05, 1.05)
    ax_label.set_xlabel('标签值')
    ax_label.set_title('标签')
    ax_label.set_yticklabels([])
    ax_label.grid(True, alpha=0.3)

    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def show_fracture_data(file_path, showFun=None, max_samples=500,
                       save_path=None):
    """
    Visualize showFun values and labels of fracture data to analyze label accuracy.

    Automatically detects the return type of showFun:
      - single float -> accumulate into a feature curve, with the label curve on the right
      - list/array -> accumulate into a matrix heatmap, with the label curve on the right

    Parameters
    ----------
    file_path : str
        Path to the .npy data file
    showFun : callable, optional
        Function signature (pre, post) -> float | list | np.ndarray
        Default: compute the post-minus-pre difference curve of channel 1
    max_samples : int
        Maximum number of samples to display; uniformly subsampled if exceeded
    save_path : str, optional
        Image save path; defaults to show_{file name}.png in the script directory

    Returns
    -------
    save_path : str
    """
    # Load data
    pre_list, post_list, labels = load_npy(file_path)
    total = len(labels)

    if showFun is None:
        showFun = default_showFun

    # Uniformly subsample if the limit is exceeded
    indices = None
    if total > max_samples:
        indices = np.linspace(0, total - 1, max_samples, dtype=int)
        pre_sampled = [pre_list[i] for i in indices]
        post_sampled = [post_list[i] for i in indices]
        labels_sampled = labels[indices]
    else:
        pre_sampled = pre_list
        post_sampled = post_list
        labels_sampled = labels
        max_samples = total

    # Compute the show values
    show_vals = _compute_show_values(pre_sampled, post_sampled, showFun)

    # Detect the type
    scalar_mode = _is_scalar(show_vals[0])

    # Build the save path
    fname = os.path.basename(file_path)
    if save_path is None:
        base = os.path.splitext(fname)[0]
        save_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            f'show_{base}.png')

    # Plot
    if scalar_mode:
        _plot_scalar(show_vals, labels_sampled, fname, total, save_path)
    else:
        _plot_matrix(show_vals, labels_sampled, fname, total, max_samples,
                     save_path)

    print(f"图片已保存至: {save_path}")
    return save_path


if __name__ == '__main__':
    # Demo: show field well data
    file_name = os.listdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        '..', 'preprocess', 'field'))
    for file in file_name:
        if file.endswith('.npy'):
            data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     '..', 'preprocess', 'field', file)
            show_fracture_data(data_path)

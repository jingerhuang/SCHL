"""
STC 管道可视化测试
输入: datas/preprocess/simulation/煤岩_水/煤岩_水_0.1.npy (8x400)
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seismic.torch_stc import calculate_stc_two_pass, stc_to_numpy

# 统一物理场色图（单一来源：visualization/palette.COLORMAPS['physical']）
from visualization.palette import COLORMAPS

# ---- 加载数据 ----
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                         'datas', 'preprocess', 'simulation', '煤岩_水', '煤岩_水_0.1.npy')
data = np.load(DATA_PATH)  # (8, 400)
dt = 0.000036
time = np.arange(400) * dt

print(f"数据形状: {data.shape}")
print(f"时间范围: {time[0]:.6f} ~ {time[-1]:.6f} s")

# ---- 运行 STC 两遍扫描（管道已内置尾部裁剪） ----
stc, s_axis, t_axis, v_range = calculate_stc_two_pass(data,3000)
stc_np, s_np, t_np = stc_to_numpy(stc, s_axis, t_axis)
v_axis = 1.0 / s_np

print(f"检测速度范围: {v_range[0]:.0f} ~ {v_range[1]:.0f} m/s")
print(f"STC 输出时间范围: {t_np[0]*1e3:.2f} ~ {t_np[-1]*1e3:.2f} ms")

# ---- 可视化（匹配 seismic_class.show_STC 风格） ----
fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                         gridspec_kw={'width_ratios': [1, 1.4]})

# --- 左: 波形图 ---
ax_wave = axes[0]
offset = np.max(np.abs(data)) * 2.2
for i in range(8):
    ax_wave.plot(time * 1e3, data[i] - offset * i, linewidth=0.6, color=f'C{i}')
ax_wave.set_xlabel('时间 (ms)')
ax_wave.set_ylabel('接收器编号')
ax_wave.set_yticks([-offset * i for i in range(8)])
ax_wave.set_yticklabels([f'R{i + 1}' for i in range(8)])
ax_wave.set_title(f'波形 (8 接收器)')

# --- 右: STC 图（与 show_STC 同风格） ---
ax_stc = axes[1]
mesh = ax_stc.pcolormesh(t_np, s_np, stc_np,
                         shading='auto', cmap=COLORMAPS['physical'])
ax_stc.set_xlabel('时间/s')
ax_stc.set_ylabel('速度 (m/s)')
ax_stc.set_title(f'STC图\n自动阈值 {v_range[0]:.0f}~{v_range[1]:.0f} m/s')

plt.colorbar(mesh, ax=ax_stc, label='STC')
plt.tight_layout()
plt.show()

#测井信号处理工具
#Logging signal processing tool
import matplotlib.pyplot as plt
import 时间慢度模块
from SeismicClass import seismicData
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.signal import find_peaks,savgol_filter,butter, lfilter,hilbert
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import linregress
from scipy.interpolate import interp1d
import math
def get_包络(data):
    analytic_signal = hilbert(data)
    amplitude_envelope = abs(analytic_signal)
    return amplitude_envelope
# 定义带通滤波器函数
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    #lowcut 低截止频率 highcut 高截止频率
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y

def getMaxForHz(data, fs):
    """
    获取数据中强度最大的频率。

    参数:
    data (numpy.ndarray): 输入信号数据。
    fs (float): 采样频率，单位为 Hz。

    返回:
    float: 强度最大的频率，单位为 Hz。
    """
    # 计算傅里叶变换
    fft_values = np.fft.fft(data)
    # 计算频率轴
    freqs = np.fft.fftfreq(len(data), 1/fs)
    # 计算频谱的幅度
    fft_magnitude = np.abs(fft_values)
    # 找到最大幅度对应的频率索引
    max_index = np.argmax(fft_magnitude)
    # 返回最大幅度对应的频率
    return abs(freqs[max_index])

def getCenterForHz(data, fs):
    """
    获取数据中中心频率。

    参数:
    data (numpy.ndarray): 输入信号数据。
    fs (float): 采样频率，单位为 Hz。

    返回:
    float: 中心频率，单位为 Hz。
    """
    # # 计算傅里叶变换
    # fft_values = np.fft.fft(data)
    # # 计算频率轴
    # freqs = np.fft.fftfreq(len(data), 1/fs)
    fft_values,freqs = time_to_frequency(data,1/fs)
    # 计算频谱的幅度
    fft_magnitude = np.abs(fft_values)
    PositiveIndex = np.where(freqs > 0)
    freqs = freqs[PositiveIndex]
    fft_magnitude = fft_magnitude[PositiveIndex]
    centerHz=np.sum(freqs*fft_magnitude)/np.sum(fft_magnitude)
    return centerHz

def 包络滤波(data,low:int=0.01):
    包络线 = get_包络(data)
    # 获取最大值索引
    max_index = np.argmax(包络线)
    # 获取低于系数*最大值的索引
    lower_index = np.where(包络线 < np.max(包络线) *low)[0]
    
    if lower_index.size == 0:
        # 如果 lower_index 为空，直接返回原始数据
        return data
    
    # 找到最大值索引之后的第一个低于阈值的索引
    up_index = next((i for i in range(max_index, len(data)) if i in lower_index), max_index)
    # 找到最大值索引之前的第一个低于阈值的索引
    low_index = next((i for i in range(max_index, -1, -1) if i in lower_index), max_index)
    
    # 使不在范围内的数值归零
    data[:low_index] = 0
    data[up_index+1:] = 0
    
    return data

import numpy as np
from scipy.signal import hilbert
from scipy.stats import linregress
import matplotlib.pyplot as plt
from typing import Tuple, Union

def get_Q(startNum: int, endNum: int, timeInterval: float, data: np.ndarray, isShow: bool = False) -> Tuple[float, float]:
    """
    获取散射波斜率 (用于估算 Q 值)
    
    Parameters:
    -----------
    startNum : int
        开始索引
    endNum : int
        结束索引
    timeInterval : float
        时间采样间隔 (dt)
    data : np.ndarray
        输入的一维波形数据
    isShow : bool
        是否显示过程图像 (包络的对数曲线及拟合直线)

    Returns:
    --------
    slope : float
        斜率 k (通常为负值，代表衰减率)
    intercept : float
        截距 b
    """
    
    # 1. 数据预处理与归一化
    max_val = np.max(np.abs(data))
    if max_val == 0:
        raise ValueError("输入数据全为0，无法计算。")
        
    data_normalized = data / max_val
    
    # 2. 希尔伯特变换提取包络
    analytic_signal = hilbert(data_normalized)
    envelope = np.abs(analytic_signal)
    
    # 3. 截取感兴趣区间
    # 加一个极小值 eps 防止 log(0) 报错
    eps = 1e-12 
    envelope_segment = envelope[startNum:endNum]
    envelope_segment = np.clip(envelope_segment, eps, None) # 确保大于0
    
    log_envelope = np.log(envelope_segment)
    
    # 4. 构建时间轴
    # 直接使用 linspace 保证长度严格匹配，避免浮点数误差导致的长度不一
    t_start = startNum * timeInterval
    t_end = endNum * timeInterval
    num_points = len(log_envelope)
    time_axis = np.linspace(t_start, t_end, num_points, endpoint=False)
    
    # 5. 线性回归
    # slope: 斜率, intercept: 截距
    slope, intercept, r_value, p_value, std_err = linregress(time_axis, log_envelope)
    
    # 6. 可视化 (可选)
    if isShow:
        plt.figure(figsize=(10, 6))
        plt.plot(time_axis, log_envelope, label='Log Envelope Data', alpha=0.6)
        plt.plot(time_axis, slope * time_axis + intercept, 'r-', label=f'Linear Fit: y={slope:.2f}x + {intercept:.2f}')
        
        plt.xlabel('Time (s)')
        plt.ylabel('Log Amplitude')
        plt.title(f'Scattering Wave Slope Analysis\nR-squared: {r_value**2:.4f}')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.show()
        
    return slope, intercept


def 能量差距计算(WaveArray0,WaveArray1):
    if len(WaveArray0)!=len(WaveArray1):
        print("波形长度不一致")
        return
    else:
        # print("波形长度一致")
        WaveArray0=np.array(WaveArray0)
        WaveArray1=np.array(WaveArray1)
        #求包络阵列
        WaveArray0_Envelope=np.abs(signal.hilbert(WaveArray0))
        WaveArray1_Envelope=np.abs(signal.hilbert(WaveArray1))
        # outData=WaveArray1_Envelope-WaveArray0_Envelope
        return np.maximum(WaveArray1_Envelope - WaveArray0_Envelope, 0)
    
def show变密度图(地层数据阵列,name,传感器编号,输出文件夹=None,overlen=None):
    图像阵列 = np.zeros((len(地层数据阵列), len(地层数据阵列[0].getTime())))
    for i in range(len(地层数据阵列)):
        图像阵列[-1-i, :] = 地层数据阵列[i].getData(传感器编号)

    # 计算坐标轴标签
    XlabOne = 地层数据阵列[0].getTime()[1] - 地层数据阵列[0].getTime()[0]
    ylabOne = 0.15
    Xlab = np.arange(0, 图像阵列.shape[1] * XlabOne, XlabOne)*2100
    Ylab = np.arange(0, 图像阵列.shape[0] * ylabOne, ylabOne)+3+0.1524*(传感器编号-1)
    Xindex = np.arange(0, 图像阵列.shape[1], 1)
    Yindex = np.arange(0, 图像阵列.shape[0], 1)
    # 绘制图像
    plt.figure(figsize=(12, 8))  # 设置图形大小
    plt.imshow(图像阵列, aspect='auto', cmap='viridis')  # 使用'auto'自适应宽高比；物理场统一 viridis（感知均匀、色盲友好）
    plt.colorbar(label='能量差距')  # 添加颜色条以表示能量差距的数值

    # 设置X轴标签
    plt.xticks(Xindex[::100], Xlab[::100],rotation=30)  # 每隔10个时间点显示一个标签，避免标签过于密集
    plt.xlabel('距离/m')
    # 设置Y轴标签
    plt.yticks(Yindex[::-10], Ylab[::10])  # 每隔10个深度点显示一个标签，避免标签过于密集
    plt.ylabel('深度/m')

    # 设置colorbar的范围
    # plt.clim(0.6, 1)
    # 添加标题
    plt.title(f'{name}传感器编号 {传感器编号} 的变密度图像')
    if 输出文件夹 is not None:
        plt.savefig(f'{输出文件夹}/{name}传感器编号 {传感器编号} 的变密度图像.png')
    # 显示图形
    plt.show()

def show能量差距图像(无缝隙,有缝隙,传感器编号,name,输出文件夹=None,spV=2100,d=0.1524,first=3,endlen=None,overlen=None):
    图像阵列 = np.zeros((len(有缝隙), len(有缝隙[0].getTime())))
    for i in range(len(有缝隙)):
        当前深度有缝隙 = 有缝隙[i].getData(传感器编号)
        当前深度无缝隙 = 无缝隙[i].getData(传感器编号)
        图像阵列[-1-i, :] = 能量差距计算(当前深度无缝隙, 当前深度有缝隙)
     # 计算坐标轴标签
    XlabOne = 有缝隙[0].getTime()[1] - 有缝隙[0].getTime()[0]
    ylabOne = 0.15
    if endlen is not None:
        endDepth = int((endlen/spV)/XlabOne)
        梯度系数 = 80
        print(max(0,endDepth-梯度系数),min(图像阵列.shape[1],endDepth+梯度系数))
        原始矩阵 = 图像阵列[:,:max(0,endDepth-梯度系数)]
        缓滤矩阵 = 图像阵列[:,max(0,endDepth-梯度系数):min(图像阵列.shape[1],endDepth+梯度系数)]
        gradient = np.linspace(1, 0.1, 缓滤矩阵.shape[1])  
        gradient_matrix = np.tile(gradient, (缓滤矩阵.shape[0], 1))  
        缓滤矩阵 = 缓滤矩阵*gradient_matrix
        强滤矩阵 = 图像阵列[:,min(图像阵列.shape[1],endDepth+梯度系数):]*0.1
        # print(原始矩阵.shape,缓滤矩阵.shape,强滤矩阵.shape)
        图像阵列 = np.concatenate((原始矩阵,缓滤矩阵,强滤矩阵),axis=1)
    # 计算坐标轴标签
    if overlen is not None:
        overDepth = int((overlen/spV)/XlabOne)
        # print(overDepth)
        图像阵列 = 图像阵列[:,:max(0,overDepth)]
    print(图像阵列.shape)
    Xlab = np.arange(0, 图像阵列.shape[1] * XlabOne, XlabOne)*spV
    Ylab = np.arange(0, 图像阵列.shape[0] * ylabOne, ylabOne)+first+d*(传感器编号-1)
    Xindex = np.arange(0, 图像阵列.shape[1], 1)
    Yindex = np.arange(0, 图像阵列.shape[0], 1)
    # 绘制图像
    plt.figure(figsize=(12, 8))  # 设置图形大小
    plt.imshow(图像阵列, aspect='auto', cmap='viridis')  # 使用'auto'自适应宽高比；物理场统一 viridis（感知均匀、色盲友好）
    plt.colorbar(label='能量差距')  # 添加颜色条以表示能量差距的数值

    # 设置X轴标签
    plt.xticks(Xindex[::100], Xlab[::100],rotation=30)  # 每隔10个时间点显示一个标签，避免标签过于密集
    plt.xlabel('距离/m')
    # 设置Y轴标签
    plt.yticks(Yindex[::-10], Ylab[::10])  # 每隔10个深度点显示一个标签，避免标签过于密集
    plt.ylabel('深度/m')
    # 设置colorbar的范围
    plt.clim(0.4* np.max(缓滤矩阵),1.1*np.max(缓滤矩阵))
    # 添加标题
    plt.title(f'{name}传感器编号 {传感器编号} 的能量差距图像')
    # print(f'{name}传感器编号 {传感器编号} 的能量差距图像')
    if 输出文件夹 is not None:
        plt.savefig(f"{输出文件夹}/{name}传感器编号{传感器编号} 的能量差距图像.png")
    # 显示图形
    plt.show()

# 生成波动矩阵
def generate_fluctuation_matrix(original_array, target_correlation):
    # 计算原矩阵的均值和标准差
    mean = np.mean(original_array)
    std = np.std(original_array)
    
    # 生成一个与原矩阵相关的新矩阵
    # 使用线性组合和随机噪声来控制相关性
    # np.random.seed(42)  # 确保结果可复现
    noise = np.random.normal(0, std * 0.2, len(original_array))  # 随机噪声
    
    # 生成波动权重（每个点位的波动大小不同）
    weights = np.random.uniform(0.5, 1.5, len(original_array))
    weights = weights / np.sum(weights) * len(weights)  # 归一化权重
    
    # 构造波动矩阵
    fluctuation_array = original_array + weights * noise
    
    # 调整相关性
    correlation = np.corrcoef(original_array, fluctuation_array)[0, 1]
    if abs(correlation) < abs(target_correlation):
        # 如果相关性不足，增加线性组合的权重
        alpha = target_correlation / correlation
        fluctuation_array = alpha * fluctuation_array + (1 - alpha) * original_array
    
    return fluctuation_array

def fk_filter(data, vmax, vmin, fmax, fmin, dt, dx=0.1524):
    """
    FK滤波函数
    
    参数:
        data: 输入的二维矩阵数据【幅值=f(时间，传感器)】
        dt: 采样时间间隔
        dx: 接收器空间距离
        vmax: 最大速度
        vmin: 最小速度
        fmax: 最大频率
        fmin: 最小频率
        
    返回:
        经过滤波后的二维矩阵数据
    """
    nt, nx = data.shape
    kx = np.fft.fftfreq(nx, d=dx)
    ft = np.fft.fftshift(np.fft.fftfreq(nt, d=dt))
    
    # 构建F-K域掩膜
    mask = np.zeros((nt, nx), dtype=bool)
    for i in range(nt):
        for j in range(nx):
            f = ft[i]
            k = kx[j]
            if fmin <= f <= fmax and vmin <= abs(f / k) <= vmax:
                mask[i, j] = True
                
    # 计算傅里叶变换
    fft_data = np.fft.fft2(data)
    fft_data_shifted = np.fft.fftshift(fft_data)
    
    # 应用掩膜
    filtered_fft_data_shifted = fft_data_shifted * mask
    
    # 计算逆傅里叶变换
    filtered_fft_data = np.fft.ifftshift(filtered_fft_data_shifted)
    filtered_data = np.fft.ifft2(filtered_fft_data).real
    
    return filtered_data

def getMaxforTime(data,startTime,endTime):
    """
    获取波形最大值对应的时间点
    """
    # maxValue = np.max(data)
    maxIndex = np.argmax(data)
    indexLen = len(data)
    TimeList = np.linspace(startTime,endTime,indexLen)
    return TimeList[maxIndex]

def resize_2d_array(arr, new_x_res, new_y_res):
    # 获取原始数组的尺寸
    original_x_res, original_y_res = arr.shape
    
    # 创建原始坐标网格
    x_original = np.linspace(0, 1, original_x_res)
    y_original = np.linspace(0, 1, original_y_res)
    
    # 创建新的坐标网格
    x_new = np.linspace(0, 1, new_x_res)
    y_new = np.linspace(0, 1, new_y_res)
    
    # 创建插值器对象
    interpolator = RegularGridInterpolator((x_original, y_original), arr)
    
    # 构造新的点对进行插值
    points = np.array(np.meshgrid(x_new, y_new)).T.reshape(-1, 2)
    
    # 计算新数组
    new_arr = interpolator(points).reshape(new_x_res, new_y_res)
    
    return new_arr

def resize_1d_array(arr, new_x_res):
    # 获取原始数组的尺寸
    original_x_res = len(arr)
    
    # 创建原始坐标网格
    x_original = np.linspace(0, 1, original_x_res)
    
    # 创建新的坐标网格
    x_new = np.linspace(0, 1, new_x_res)
    interpolator = interp1d(x_original, arr)
    new_arr = interpolator(x_new)
    return new_arr


def getIndex(target_data, data_array):
    """
    查找目标值在数据数组中的索引
    
    参数:
    target_data (float): 要查找的目标值
    data_array (np.ndarray): 单调递增的数据数组
    
    返回:
    int: 目标值在数组中的索引
    """
    # 检查输入是否为numpy数组
    if not isinstance(data_array, np.ndarray):
        raise TypeError("data_array 必须是numpy数组")
    
    # 验证数组是否为单调递增
    if not np.all(np.diff(data_array) >= 0):
        raise ValueError("data_array 必须是单调递增的")
    
    # 处理边界条件
    if target_data < data_array[0]:
        return 0
    elif target_data >= data_array[-1]:
        return len(data_array) - 1
    else:
        # 使用二分法查找合适的索引
        index = np.searchsorted(data_array, target_data, side='right') - 1
        return int(index)

def time_to_frequency(time_domain_data, time_interval, desired_freq_resolution=100):
    """
    将离散时域数据转换为频域数据

    参数:
    time_domain_data: list或numpy数组，离散时域数据
    time_interval: float，相邻数据点的时间间隔(秒)
    desired_freq_resolution: float，期望的频域分辨率(频率相邻点的差值，Hz)

    返回:
    freq_domain_data: numpy数组，频域数据（复数形式）
    freq_axis: numpy数组，对应的频率轴
    """
    # 1. 原始数据参数
    original_samples = len(time_domain_data)
    original_sampling_rate = 1 / time_interval  # 采样率

    # 2. 计算所需的FFT点数以满足期望的频率分辨率
    # 频率分辨率 = 采样率 / FFT点数
    # FFT点数 = 采样率 / 频率分辨率
    required_fft_points = int(np.ceil(original_sampling_rate / desired_freq_resolution))

    # 确保FFT点数大于等于原始数据长度
    required_fft_points = max(required_fft_points, original_samples)

    # 3. 补零到所需的FFT点数
    padded_data = np.pad(
        time_domain_data,
        (0, required_fft_points - original_samples),
        mode='constant',
        constant_values=0
    )

    # 4. 执行FFT
    freq_domain_data = np.fft.fft(padded_data)  # 直接返回复数结果

    # 5. 计算频率轴
    freq_axis = np.fft.fftfreq(required_fft_points, time_interval)
    # 只取正频率部分
    positive_indices = np.where(freq_axis >= 0)
    freq_domain_data_positive = freq_domain_data[positive_indices]
    freq_axis_positive = freq_axis[positive_indices]
    # 6. 返回完整的复数频域数据和对应的频率轴
    return freq_domain_data_positive, freq_axis_positive


def getDispersionCurveGraph(dataList,dt,sensor_d,
                            SD=0.01,
                            smax=0.05,
                            smin=0.01,
                            ds=0.001,
                            f_max=7000,
                            f_min=2000,
                            desired_freq_resolution=100,
                            m=10):
    '''
    计算频散曲线图像
    input: dataList,dt
        dataList: 数据列表，多接收器，从近端接收器到远端接收器
        dt: 采样时间间隔
        sensor_d: 接收器间距
        SD: 加权标准差
        smax: 最大慢度
        smin: 最小慢度
        ds: 慢度分辨率
        f_max: 最大频率
        f_min: 最小频率
        desired_freq_resolution: 频域分辨率(频率相邻点的差值，Hz)
        m: 加权宽度
    output: 频散曲线图像矩阵
    '''
    def wnum(w_Index,f_axis):
        # 获取w_num对应的索引
        needW=f_min+(w_Index)*desired_freq_resolution
        num=np.searchsorted(f_axis,needW,side='left')
        return num
    
    def svalue(s_Index):
        # 获取w_num对应的慢度
        return smin+(s_Index)*ds
    
    def z(w_num,s,f_axis):
        # 中间系数
        w=f_axis[w_num]
        return np.exp(complex(0,-1*s*sensor_d*w))
    def lou_up(w_num,s,XList,f_axis):
        # 频散相干函数_上半
        z_value=z(w_num,s,f_axis) 
        return np.abs(np.sum(np.conj(XList[n][w_num])*z_value**(n-1) for n in range(len(XList))))
    
    def lou_down(w_num,XList):
        # 频散相干函数_下半
        N=len(XList)
        return np.sqrt(N*np.sum(np.conj(XList[n][w_num])*XList[n][w_num] for n in range(N)))
    
    def lou(w_num,s,XList,f_axis):
        # 频散曲线
        return lou_up(w_num,s,XList,f_axis)/lou_down(w_num,XList)

    def main():

        XList=[]
        xn1,f_axis=time_to_frequency(dataList[0],dt,desired_freq_resolution)
        XList.append(xn1)
        for i in range(1,len(dataList)):
            XList.append(time_to_frequency(dataList[i],dt,desired_freq_resolution)[0])
        lou_value = np.zeros(
            (
                math.ceil((f_max - f_min) / desired_freq_resolution),
                math.ceil((smax - smin) / ds)
            )
            
        )
        for s_Index in range(lou_value.shape[1]):
            for w_Index in range(lou_value.shape[0]):
                w_num=wnum(w_Index,f_axis)
                s=svalue(s_Index)
                lou_value[w_Index,s_Index]=lou(w_num,s,XList,f_axis)
        x_axis=(np.linspace(0, lou_value.shape[0], 10, dtype=int),np.linspace(f_min, f_max, 10,dtype=int))
        y_axis=(np.linspace(0, lou_value.shape[1], 10, dtype=int),np.round(np.linspace(smin,smax, 10),4))
        return lou_value.T,x_axis,y_axis
    return main()

def cut_data(data, z_Value=0):
    """
    在数据的(0,n)附近的裁剪掉一个矩阵，便于判断方向
    in
        data: 数据(n,n)
        z_Value: 覆盖值
    """
    CLen = max(1, int(len(data)/5))  # 截取长度
    out_data = np.copy(data)  # 创建数据副本以避免修改原始数据
    
    # 在数据的(0,n)附近裁剪，将指定区域覆盖为z_Value
    out_data[:CLen, -CLen:] = z_Value
    
    return out_data

def get_spectrogram_to_image(data,fs,
                            nperseg = 256, 
                            noverlap = 128,  
                            Target_resolution = 100): 
    '''
    计算频谱图，与中心频率
    input: 
        data: 波形数据
        fs: 采样频率
        nperseg: 窗长度
        noverlap: 重叠长度
        Target_resolution: 目标分辨率
    output: 
        show_data: 频谱图矩阵
        f_axis: 频率轴y轴
        t_axis: 时间轴x轴
        center_frequency: 中心频率
    '''
    n = math.ceil(math.log2(fs/Target_resolution))
    nfft = 2**n  
    f,t,Sxx=signal.stft(data,fs,window='hann',
                               nperseg=nperseg,
                               noverlap=noverlap,
                               nfft=nfft,
    )#mode='psd')
    center_frequency = np.zeros(len(t))
    Sxx = np.abs(Sxx)
    for i in range(len(t)):
        numerator = np.sum(f * Sxx[:, i])  # 分子：加权和 * df
        denominator = np.sum(Sxx[:, i])    # 分母：总功率 * df
        fc_i = numerator / denominator  # 中心频率
        center_frequency[i] = fc_i
    center_frequency = np.convolve(center_frequency, np.ones(50)/50, mode='same')
    return Sxx,f,t,center_frequency

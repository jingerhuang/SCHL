# Well-log signal processing tool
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
# Define the band-pass filter function
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    #lowcut low cutoff frequency, highcut high cutoff frequency
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y

def getMaxForHz(data, fs):
    """
    Get the frequency with the maximum magnitude in the data.

    Parameters:
    data (numpy.ndarray): input signal data.
    fs (float): sampling frequency in Hz.

    Returns:
    float: frequency with the maximum magnitude, in Hz.
    """
    # Compute the Fourier transform
    fft_values = np.fft.fft(data)
    # Compute the frequency axis
    freqs = np.fft.fftfreq(len(data), 1/fs)
    # Compute the spectrum magnitude
    fft_magnitude = np.abs(fft_values)
    # Find the frequency index of the maximum magnitude
    max_index = np.argmax(fft_magnitude)
    # Return the frequency of the maximum magnitude
    return abs(freqs[max_index])

def getCenterForHz(data, fs):
    """
    Get the center frequency of the data.

    Parameters:
    data (numpy.ndarray): input signal data.
    fs (float): sampling frequency in Hz.

    Returns:
    float: center frequency in Hz.
    """
    # # Compute the Fourier transform
    # fft_values = np.fft.fft(data)
    # # Compute the frequency axis
    # freqs = np.fft.fftfreq(len(data), 1/fs)
    fft_values,freqs = time_to_frequency(data,1/fs)
    # Compute the spectrum magnitude
    fft_magnitude = np.abs(fft_values)
    PositiveIndex = np.where(freqs > 0)
    freqs = freqs[PositiveIndex]
    fft_magnitude = fft_magnitude[PositiveIndex]
    centerHz=np.sum(freqs*fft_magnitude)/np.sum(fft_magnitude)
    return centerHz

def 包络滤波(data,low:int=0.01):
    包络线 = get_包络(data)
    # Find the index of the maximum
    max_index = np.argmax(包络线)
    # Find the indices below factor * maximum
    lower_index = np.where(包络线 < np.max(包络线) *low)[0]
    
    if lower_index.size == 0:
        # If lower_index is empty, return the original data directly
        return data
    
    # Find the first index below the threshold after the maximum index
    up_index = next((i for i in range(max_index, len(data)) if i in lower_index), max_index)
    # Find the first index below the threshold before the maximum index
    low_index = next((i for i in range(max_index, -1, -1) if i in lower_index), max_index)
    
    # Zero out values outside the range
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
    Get the scattered-wave slope (used to estimate the Q value)
    
    Parameters:
    -----------
    startNum : int
        start index
    endNum : int
        end index
    timeInterval : float
        time sampling interval (dt)
    data : np.ndarray
        input 1D waveform data
    isShow : bool
        whether to show the process figure (log envelope curve and fitted line)

    Returns:
    --------
    slope : float
        slope k (usually negative, representing the decay rate)
    intercept : float
        intercept b
    """
    
    # 1. Data preprocessing and normalization
    max_val = np.max(np.abs(data))
    if max_val == 0:
        raise ValueError("输入数据全为0，无法计算。")
        
    data_normalized = data / max_val
    
    # 2. Extract the envelope via Hilbert transform
    analytic_signal = hilbert(data_normalized)
    envelope = np.abs(analytic_signal)
    
    # 3. Crop the range of interest
    # Add a tiny eps to prevent log(0) errors
    eps = 1e-12 
    envelope_segment = envelope[startNum:endNum]
    envelope_segment = np.clip(envelope_segment, eps, None) # ensure values are > 0
    
    log_envelope = np.log(envelope_segment)
    
    # 4. Build the time axis
    # Use linspace directly to guarantee an exact length match and avoid floating-point length mismatches
    t_start = startNum * timeInterval
    t_end = endNum * timeInterval
    num_points = len(log_envelope)
    time_axis = np.linspace(t_start, t_end, num_points, endpoint=False)
    
    # 5. Linear regression
    # slope: slope, intercept: intercept
    slope, intercept, r_value, p_value, std_err = linregress(time_axis, log_envelope)
    
    # 6. Visualization (optional)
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
        # Compute the envelope array
        WaveArray0_Envelope=np.abs(signal.hilbert(WaveArray0))
        WaveArray1_Envelope=np.abs(signal.hilbert(WaveArray1))
        # outData=WaveArray1_Envelope-WaveArray0_Envelope
        return np.maximum(WaveArray1_Envelope - WaveArray0_Envelope, 0)
    
def show变密度图(地层数据阵列,name,传感器编号,输出文件夹=None,overlen=None):
    图像阵列 = np.zeros((len(地层数据阵列), len(地层数据阵列[0].getTime())))
    for i in range(len(地层数据阵列)):
        图像阵列[-1-i, :] = 地层数据阵列[i].getData(传感器编号)

    # Compute the axis labels
    XlabOne = 地层数据阵列[0].getTime()[1] - 地层数据阵列[0].getTime()[0]
    ylabOne = 0.15
    Xlab = np.arange(0, 图像阵列.shape[1] * XlabOne, XlabOne)*2100
    Ylab = np.arange(0, 图像阵列.shape[0] * ylabOne, ylabOne)+3+0.1524*(传感器编号-1)
    Xindex = np.arange(0, 图像阵列.shape[1], 1)
    Yindex = np.arange(0, 图像阵列.shape[0], 1)
    # Draw the image
    plt.figure(figsize=(12, 8))  # Set the figure size
    plt.imshow(图像阵列, aspect='auto', cmap='viridis')  # Use 'auto' to adapt the aspect ratio; physical fields consistently use viridis (perceptually uniform, colorblind friendly)
    plt.colorbar(label='能量差距')  # Add a colorbar for the energy difference values

    # Set the x-axis labels
    plt.xticks(Xindex[::100], Xlab[::100],rotation=30)  # Show a label every 10 time points to avoid overly dense labels
    plt.xlabel('距离/m')
    # Set the y-axis labels
    plt.yticks(Yindex[::-10], Ylab[::10])  # Show a label every 10 depth points to avoid overly dense labels
    plt.ylabel('深度/m')

    # Set the colorbar range
    # plt.clim(0.6, 1)
    # Add the title
    plt.title(f'{name}传感器编号 {传感器编号} 的变密度图像')
    if 输出文件夹 is not None:
        plt.savefig(f'{输出文件夹}/{name}传感器编号 {传感器编号} 的变密度图像.png')
    # Show the figure
    plt.show()

def show能量差距图像(无缝隙,有缝隙,传感器编号,name,输出文件夹=None,spV=2100,d=0.1524,first=3,endlen=None,overlen=None):
    图像阵列 = np.zeros((len(有缝隙), len(有缝隙[0].getTime())))
    for i in range(len(有缝隙)):
        当前深度有缝隙 = 有缝隙[i].getData(传感器编号)
        当前深度无缝隙 = 无缝隙[i].getData(传感器编号)
        图像阵列[-1-i, :] = 能量差距计算(当前深度无缝隙, 当前深度有缝隙)
     # Compute the axis labels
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
    # Compute the axis labels
    if overlen is not None:
        overDepth = int((overlen/spV)/XlabOne)
        # print(overDepth)
        图像阵列 = 图像阵列[:,:max(0,overDepth)]
    print(图像阵列.shape)
    Xlab = np.arange(0, 图像阵列.shape[1] * XlabOne, XlabOne)*spV
    Ylab = np.arange(0, 图像阵列.shape[0] * ylabOne, ylabOne)+first+d*(传感器编号-1)
    Xindex = np.arange(0, 图像阵列.shape[1], 1)
    Yindex = np.arange(0, 图像阵列.shape[0], 1)
    # Draw the image
    plt.figure(figsize=(12, 8))  # Set the figure size
    plt.imshow(图像阵列, aspect='auto', cmap='viridis')  # Use 'auto' to adapt the aspect ratio; physical fields consistently use viridis (perceptually uniform, colorblind friendly)
    plt.colorbar(label='能量差距')  # Add a colorbar for the energy difference values

    # Set the x-axis labels
    plt.xticks(Xindex[::100], Xlab[::100],rotation=30)  # Show a label every 10 time points to avoid overly dense labels
    plt.xlabel('距离/m')
    # Set the y-axis labels
    plt.yticks(Yindex[::-10], Ylab[::10])  # Show a label every 10 depth points to avoid overly dense labels
    plt.ylabel('深度/m')
    # Set the colorbar range
    plt.clim(0.4* np.max(缓滤矩阵),1.1*np.max(缓滤矩阵))
    # Add the title
    plt.title(f'{name}传感器编号 {传感器编号} 的能量差距图像')
    # print(f'{name}传感器编号 {传感器编号} 的能量差距图像')
    if 输出文件夹 is not None:
        plt.savefig(f"{输出文件夹}/{name}传感器编号{传感器编号} 的能量差距图像.png")
    # Show the figure
    plt.show()

# Generate the fluctuation matrix
def generate_fluctuation_matrix(original_array, target_correlation):
    # Compute the mean and standard deviation of the original matrix
    mean = np.mean(original_array)
    std = np.std(original_array)
    
    # Generate a new matrix correlated with the original matrix
    # Control the correlation using a linear combination and random noise
    # np.random.seed(42)  # Ensure reproducible results
    noise = np.random.normal(0, std * 0.2, len(original_array))  # random noise
    
    # Generate fluctuation weights (each point fluctuates by a different amount)
    weights = np.random.uniform(0.5, 1.5, len(original_array))
    weights = weights / np.sum(weights) * len(weights)  # normalize weights
    
    # Build the fluctuation matrix
    fluctuation_array = original_array + weights * noise
    
    # Adjust the correlation
    correlation = np.corrcoef(original_array, fluctuation_array)[0, 1]
    if abs(correlation) < abs(target_correlation):
        # If the correlation is insufficient, increase the weight of the linear combination
        alpha = target_correlation / correlation
        fluctuation_array = alpha * fluctuation_array + (1 - alpha) * original_array
    
    return fluctuation_array

def fk_filter(data, vmax, vmin, fmax, fmin, dt, dx=0.1524):
    """
    FK filter function
    
    Parameters:
        data: input 2D matrix data [amplitude = f(time, sensor)]
        dt: sampling time interval
        dx: spatial distance between receivers
        vmax: maximum velocity
        vmin: minimum velocity
        fmax: maximum frequency
        fmin: minimum frequency
        
    Returns:
        the filtered 2D matrix data
    """
    nt, nx = data.shape
    kx = np.fft.fftfreq(nx, d=dx)
    ft = np.fft.fftshift(np.fft.fftfreq(nt, d=dt))
    
    # Build the F-K domain mask
    mask = np.zeros((nt, nx), dtype=bool)
    for i in range(nt):
        for j in range(nx):
            f = ft[i]
            k = kx[j]
            if fmin <= f <= fmax and vmin <= abs(f / k) <= vmax:
                mask[i, j] = True
                
    # Compute the Fourier transform
    fft_data = np.fft.fft2(data)
    fft_data_shifted = np.fft.fftshift(fft_data)
    
    # Apply the mask
    filtered_fft_data_shifted = fft_data_shifted * mask
    
    # Compute the inverse Fourier transform
    filtered_fft_data = np.fft.ifftshift(filtered_fft_data_shifted)
    filtered_data = np.fft.ifft2(filtered_fft_data).real
    
    return filtered_data

def getMaxforTime(data,startTime,endTime):
    """
    Get the time point corresponding to the waveform maximum
    """
    # maxValue = np.max(data)
    maxIndex = np.argmax(data)
    indexLen = len(data)
    TimeList = np.linspace(startTime,endTime,indexLen)
    return TimeList[maxIndex]

def resize_2d_array(arr, new_x_res, new_y_res):
    # Get the size of the original array
    original_x_res, original_y_res = arr.shape
    
    # Create the original coordinate grid
    x_original = np.linspace(0, 1, original_x_res)
    y_original = np.linspace(0, 1, original_y_res)
    
    # Create the new coordinate grid
    x_new = np.linspace(0, 1, new_x_res)
    y_new = np.linspace(0, 1, new_y_res)
    
    # Create the interpolator object
    interpolator = RegularGridInterpolator((x_original, y_original), arr)
    
    # Build the new point pairs for interpolation
    points = np.array(np.meshgrid(x_new, y_new)).T.reshape(-1, 2)
    
    # Compute the new array
    new_arr = interpolator(points).reshape(new_x_res, new_y_res)
    
    return new_arr

def resize_1d_array(arr, new_x_res):
    # Get the size of the original array
    original_x_res = len(arr)
    
    # Create the original coordinate grid
    x_original = np.linspace(0, 1, original_x_res)
    
    # Create the new coordinate grid
    x_new = np.linspace(0, 1, new_x_res)
    interpolator = interp1d(x_original, arr)
    new_arr = interpolator(x_new)
    return new_arr


def getIndex(target_data, data_array):
    """
    Find the index of a target value in a data array
    
    Parameters:
    target_data (float): the target value to look up
    data_array (np.ndarray): monotonically increasing data array
    
    Returns:
    int: index of the target value in the array
    """
    # Check whether the input is a numpy array
    if not isinstance(data_array, np.ndarray):
        raise TypeError("data_array 必须是numpy数组")
    
    # Verify that the array is monotonically increasing
    if not np.all(np.diff(data_array) >= 0):
        raise ValueError("data_array 必须是单调递增的")
    
    # Handle boundary conditions
    if target_data < data_array[0]:
        return 0
    elif target_data >= data_array[-1]:
        return len(data_array) - 1
    else:
        # Use binary search to find the proper index
        index = np.searchsorted(data_array, target_data, side='right') - 1
        return int(index)

def time_to_frequency(time_domain_data, time_interval, desired_freq_resolution=100):
    """
    Convert discrete time-domain data into frequency-domain data

    Parameters:
    time_domain_data: list or numpy array, discrete time-domain data
    time_interval: float, time interval between adjacent data points (seconds)
    desired_freq_resolution: float, desired frequency resolution (difference between adjacent frequency points, Hz)

    Returns:
    freq_domain_data: numpy array, frequency-domain data (complex form)
    freq_axis: numpy array, the corresponding frequency axis
    """
    # 1. Original data parameters
    original_samples = len(time_domain_data)
    original_sampling_rate = 1 / time_interval  # sampling rate

    # 2. Compute the required number of FFT points to meet the desired frequency resolution
    # frequency resolution = sampling rate / FFT points
    # FFT points = sampling rate / frequency resolution
    required_fft_points = int(np.ceil(original_sampling_rate / desired_freq_resolution))

    # Ensure the number of FFT points is at least the original data length
    required_fft_points = max(required_fft_points, original_samples)

    # 3. Zero-pad to the required number of FFT points
    padded_data = np.pad(
        time_domain_data,
        (0, required_fft_points - original_samples),
        mode='constant',
        constant_values=0
    )

    # 4. Perform the FFT
    freq_domain_data = np.fft.fft(padded_data)  # return the complex result directly

    # 5. Compute the frequency axis
    freq_axis = np.fft.fftfreq(required_fft_points, time_interval)
    # Keep only the positive frequencies
    positive_indices = np.where(freq_axis >= 0)
    freq_domain_data_positive = freq_domain_data[positive_indices]
    freq_axis_positive = freq_axis[positive_indices]
    # 6. Return the full complex frequency-domain data and the corresponding frequency axis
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
    Compute the dispersion curve image
    input: dataList,dt
        dataList: data list, multiple receivers, from the near receiver to the far receiver
        dt: sampling time interval
        sensor_d: spacing between receivers
        SD: weighted standard deviation
        smax: maximum slowness
        smin: minimum slowness
        ds: slowness resolution
        f_max: maximum frequency
        f_min: minimum frequency
        desired_freq_resolution: frequency resolution (difference between adjacent frequency points, Hz)
        m: weighting width
    output: dispersion curve image matrix
    '''
    def wnum(w_Index,f_axis):
        # Get the index corresponding to w_num
        needW=f_min+(w_Index)*desired_freq_resolution
        num=np.searchsorted(f_axis,needW,side='left')
        return num
    
    def svalue(s_Index):
        # Get the slowness corresponding to w_num
        return smin+(s_Index)*ds
    
    def z(w_num,s,f_axis):
        # Intermediate coefficient
        w=f_axis[w_num]
        return np.exp(complex(0,-1*s*sensor_d*w))
    def lou_up(w_num,s,XList,f_axis):
        # Dispersion coherence function_upper half
        z_value=z(w_num,s,f_axis) 
        return np.abs(np.sum(np.conj(XList[n][w_num])*z_value**(n-1) for n in range(len(XList))))
    
    def lou_down(w_num,XList):
        # Dispersion coherence function_lower half
        N=len(XList)
        return np.sqrt(N*np.sum(np.conj(XList[n][w_num])*XList[n][w_num] for n in range(N)))
    
    def lou(w_num,s,XList,f_axis):
        # Dispersion curve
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
    Cut away a matrix near (0,n) of the data to help determine direction
    in
        data: data (n,n)
        z_Value: overwrite value
    """
    CLen = max(1, int(len(data)/5))  # crop length
    out_data = np.copy(data)  # create a copy to avoid modifying the original data
    
    # Crop near (0,n) of the data, overwriting the specified region with z_Value
    out_data[:CLen, -CLen:] = z_Value
    
    return out_data

def get_spectrogram_to_image(data,fs,
                            nperseg = 256, 
                            noverlap = 128,  
                            Target_resolution = 100): 
    '''
    Compute the spectrogram and the center frequency
    input: 
        data: waveform data
        fs: sampling frequency
        nperseg: window length
        noverlap: overlap length
        Target_resolution: target resolution
    output: 
        show_data: spectrogram matrix
        f_axis: frequency axis (y-axis)
        t_axis: time axis (x-axis)
        center_frequency: center frequency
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
        numerator = np.sum(f * Sxx[:, i])  # numerator: weighted sum * df
        denominator = np.sum(Sxx[:, i])    # denominator: total power * df
        fc_i = numerator / denominator  # center frequency
        center_frequency[i] = fc_i
    center_frequency = np.convolve(center_frequency, np.ones(50)/50, mode='same')
    return Sxx,f,t,center_frequency

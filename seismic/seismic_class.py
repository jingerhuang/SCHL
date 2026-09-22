import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei'] # 显示中文
matplotlib.rcParams['axes.unicode_minus'] = False # 显示负号
from scipy.signal import find_peaks, savgol_filter, hilbert
from scipy.signal import butter, lfilter
from tqdm import tqdm
from numba import jit

# 尝试导入C加速模块（需提前编译）
try:
    from stc_wrapper import calculate_stc, STCWrapper
    _HAS_C_ACCELERATION = True
except (ImportError, FileNotFoundError):
    _HAS_C_ACCELERATION = False
    calculate_stc = None
    STCWrapper = None
    print("警告：未找到C加速库 stc_wrapper，将使用纯Python实现 calculate_STC")
class seismicData():
    def __init__(self,file_name:str=None):
        self._Data={
            'time':[],
            'data':[]
        }
        if file_name!=None:
            self.loadcsv(file_name)
    def setTime(self,time:list):
        self._Data['time']=time
    def addData(self,data:list):
        self._Data['data'].append(data)
    def setData(self,data:list,num):
        while num>=len(self._Data['data']):
            self._Data['data'].append([])
        self._Data['data'][num]=data

    def setAllData(self,data:list,time:list):
        self._Data['data']=data
        self._Data['time'] = time

    def save2csv(self, file_name: str):
        data = []
        data.append(self._Data['time'])
        for i in range(len(self._Data['data'])):
            data.append(self._Data['data'][i])
        data = np.array(data).T
        pd.DataFrame(data).to_csv(file_name, index=False, header=False)

    def loadcsv(self, file_name: str):
        DF = pd.read_csv(file_name, header=None).to_numpy()
        self._Data['time'] = DF[:,0].copy()
        for i in range(1,DF.shape[1]):
            self._Data['data'].append(DF[:,i].copy()) 
        # self.standardizing()

    def standardizing(self):
        for i in range(len(self._Data['data'])):
            maxNum = np.max(np.abs(self._Data['data'][i]))
            self._Data['data'][i] = self._Data['data'][i]/maxNum

    def getTime(self):
        return self._Data['time']
    
    def getTimeIndex(self, target_time):
        time_array = np.array(self._Data['time'])
        if target_time < time_array[0]:
            return 0
        elif target_time >= time_array[-1]:
            return len(time_array) - 1
        else:
            index = np.searchsorted(time_array, target_time, side='right') - 1
            return int(index)
        
    def getDataForTime(self,target_time,num):
        """
        返回指定时间对应的数据
        num:传感器编号
        target_time:指定时间
        """
        index = self.getTimeIndex(target_time)
        return self._Data['data'][num][index]

    def getData(self,num):
        return self._Data['data'][num]
    def getDataLen(self):
        return len(self._Data['data'])
    
    def getDataMatrix(self):
        return self._Data['data']
    
    def get_envelope(self,num):
        """
        返回指定传感器的包络
        num:传感器编号
        """
        data=self._Data['data'][num]
        analytic_signal = hilbert(data)
        amplitude_envelope = abs(analytic_signal)
        return amplitude_envelope
    
    def getMaxHz(self,num):
        '''
        返回特定传感器的频率峰值对应频率
        '''
        fft_Hz=np.fft.fftfreq(len(self._Data['data'][0]), self._Data['time'][1]-self._Data['time'][0])
        fft_data=np.abs(np.fft.fft(self._Data['data'][num])[np.where(fft_Hz>0)])
        return fft_Hz[np.argmax(fft_data)]
    
    def getCenterFrequency(self, num):
        '''
        返回特定传感器的中心频率（频谱质心）
        num: 传感器编号
        '''
        dt = self._Data['time'][1] - self._Data['time'][0]
        fft_freq = np.fft.fftfreq(len(self._Data['data'][num]), dt)
        fft_data = np.abs(np.fft.fft(self._Data['data'][num]))
        
        # 只取正频率部分
        positive_freq_idx = np.where(fft_freq > 0)[0]
        if len(positive_freq_idx) == 0:
            return 0.0
            
        fft_freq = fft_freq[positive_freq_idx]
        fft_data = fft_data[positive_freq_idx]
        
        # 计算功率谱
        power_spectrum = fft_data ** 2
        
        # 计算中心频率（频谱质心）
        if np.sum(power_spectrum) != 0:
            center_frequency = np.sum(fft_freq * power_spectrum) / np.sum(power_spectrum)
        else:
            center_frequency = 0.0
            
        return center_frequency

    def BandPass(self,min_Hz,max_Hz):
        """
        带通滤波
        min_Hz:最低频率
        max_Hz:最高频率
        返回
        一个新的seismicData对象
        """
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
        outData=seismicData()
        outData.setTime(self._Data['time'])
        seismic_Times=self._Data['time']
        fs=1/(seismic_Times[1]-seismic_Times[0])
        for num in range(len(self._Data['data'])):
            data=self._Data['data'][num]
            data=butter_bandpass_filter(data,min_Hz,max_Hz,fs)#频域滤波
            outData.setData(data,num)
        return outData

    def show(self,haveamp=True,isStacking=False):
        #以时间为横轴，竖向排列，画出波形图
        max_len=max([max(i) for i in self._Data['data']])*2.5
        if isStacking:
            for i in range(len(self._Data['data'])):
                plt.plot(self._Data['time'],self._Data['data'][i],'-',label=str(i))
        else:
            for i in range(len(self._Data['data'])):
                plt.plot(self._Data['time'],self._Data['data'][i]-max_len*i,'-',label=str(i))
                if haveamp:
                    analytic_signal = hilbert(self._Data['data'][i])
                    amplitude_envelope = abs(analytic_signal)
                    plt.plot(self._Data['time'],amplitude_envelope-max_len*i,'-',label=str(i))
                    plt.plot(self._Data['time'],-amplitude_envelope-max_len*i,'-',label=str(i))
        # plt.legend()
        plt.show()
    def show_Hz(self,min_Hz=None,max_Hz=None,isStacking=False):
        def get_HzIndex(Hz_list,Hz):

            if Hz <= Hz_list[0]:

                return 0
            elif Hz >= Hz_list[-1]:

                return len(Hz_list) - 1
            else:
                index = np.searchsorted(Hz_list, Hz, side='right') - 1

                return index
        fft_Hz=np.fft.fftfreq(len(self._Data['data'][0]), self._Data['time'][1]-self._Data['time'][0])
        fft_Hz_up_one=fft_Hz[np.where(fft_Hz>0)]
        minNum=0
        maxNum=len(fft_Hz_up_one)-1
        if min_Hz!=None:minNum=get_HzIndex(fft_Hz_up_one,min_Hz)
        if max_Hz!=None:maxNum=get_HzIndex(fft_Hz_up_one,max_Hz)
        offset=0
        showDatas=[]
        for i in range(len(self._Data['data'])):
            #fft
            fft_data=np.abs(np.fft.fft(self._Data['data'][i])[np.where(fft_Hz>0)])
            if offset<np.max(fft_data):offset=np.max(fft_data)
            showDatas.append(fft_data)
        if isStacking:
            for id,showData in enumerate(showDatas):
                plt.plot(fft_Hz_up_one[minNum:maxNum],showData[minNum:maxNum],'-',label=str(id))
        else:
            for id,showData in enumerate(showDatas):
                plt.plot(fft_Hz_up_one[minNum:maxNum],showData[minNum:maxNum]-offset*id,'-',label=str(id))
        plt.legend()
        plt.show()

    def calculate_STC(self, UpVelocity=8000, LowVelocity=1000, Timewindow=200, SensorSpacing=0.1524, sResolution=600):
        """
        计算STC
        UpVelocity: 高速阈值（m/s）
        LowVelocity: 低速阈值（m/s）
        Timewindow: 时间窗长度（采样点数）
        SensorSpacing: 传感器间距（m）
        sResolution: 慢度分辨率
        """
        if _HAS_C_ACCELERATION:
            try:
                dt = self._Data['time'][1] - self._Data['time'][0]
                data_array = np.array(self._Data['data'], dtype=np.float64)
                # 使用全局函数接口，避免重复创建对象和加载库
                stc_matrix, s_axis, t_axis = calculate_stc(
                    data_array,
                    UpVelocity=UpVelocity,
                    LowVelocity=LowVelocity,
                    Timewindow=Timewindow,
                    SensorSpacing=SensorSpacing,
                    sResolution=sResolution,
                    time_step=dt
                )
                # 翻转STC矩阵以匹配速度轴方向
                stc_matrix_flipped = np.flipud(stc_matrix)
                return stc_matrix_flipped, s_axis, t_axis
            except Exception as e:
                print(f"调用C加速库失败: {e}，回退到Python实现")
        
        # --- 原始Python实现 ---
        S_scale = 10000
        # 慢度范围（s/m）
        sList = np.linspace(S_scale/UpVelocity, S_scale/LowVelocity, sResolution, dtype=np.float64)
        print(f"慢度范围：{sList[0]/S_scale:.2f} - {sList[-1]/S_scale:.2f} s/m")
        # 时间范围（采样点索引）
        tList = np.arange(0, len(self._Data['time']) - Timewindow, 1).astype(int)
        stc_matrix = np.zeros((sResolution, len(tList)), dtype=np.float64)
        
        dt = self._Data['time'][1] - self._Data['time'][0]  # 时间步长
        N = len(self._Data['data'])  # 接收器数量
        SenDt = SensorSpacing / dt  # 传感器间距/时间步长（用于慢度转换）
        DataArray = np.array(self._Data['data'], dtype=np.float64)  # 形状应为 (N, T)
        print(f"输入数据形状为 {DataArray.shape}")

        

        def STC_Count(s, T_start):
            """
            计算特定慢度s和时间起点T_start下的相干值
            """
            try:
                # 计算每个接收器的起始时间索引
                delays = (np.arange(N) * SenDt * s / S_scale + T_start).astype(int)
                # 边界检查
                if delays[-1] + Timewindow >= DataArray.shape[1]:
                    return 0.0
                upNum = 0
                lowNum = 0
                for Twindex in range(Timewindow):
                    up_sum_num = 0
                    for Nindex in range(N):
                        up_sum_num += DataArray[Nindex, Twindex + delays[Nindex]]
                    upNum += up_sum_num ** 2

                for Nindex in range(N):
                    segment = DataArray[Nindex, delays[Nindex]:delays[Nindex] + Timewindow]
                    lowNum += np.sum(segment ** 2)

                return upNum / (lowNum * N) if lowNum > 0 else 0.0
            except Exception as e:
                return 0.0

        # 循环遍历所有慢度和时间点
        for i in tqdm(range(len(sList)), desc="计算STC"):
            for t in tList:
                stc_matrix[i, t] = STC_Count(sList[i], t)
        
        # 返回STC矩阵和坐标轴信息
        sList_axis = sList / S_scale  # 慢度轴
        time_axis = tList * dt       # 时间轴
        stc_matrix_flipped = np.flipud(stc_matrix)  # 翻转矩阵以匹配速度轴方向
        return stc_matrix_flipped, sList_axis, time_axis
    def get_dominant_velocity(self, UpVelocity=8000, LowVelocity=1000, Timewindow=200, SensorSpacing=0.1524, sResolution=600, min_time=0.0, max_time=0.006):
        """
        从 STC 结果中提取最可能的波速度。

        参数:
            UpVelocity: 高速阈值（m/s）
            LowVelocity: 低速阈值（m/s）
            Timewindow: 时间窗长度（采样点数）
            SensorSpacing: 传感器间距（m）
            sResolution: 慢度分辨率
            min_time: 最小时间（秒），默认 0.0
            max_time: 最大时间（秒），默认 0.006

        返回:
            float: 最可能的波速度（m/s）
        """
        stc_matrix, s_axis, t_axis = self.calculate_STC(UpVelocity, LowVelocity, Timewindow, SensorSpacing, sResolution)
        if np.any(s_axis <= 0):
            raise ValueError("慢度轴 s_axis 必须全为正数（单位：s/m）")
        
        # 根据时间范围筛选时间索引
        time_mask = (t_axis >= min_time) & (t_axis <= max_time)
        if not np.any(time_mask):
            raise ValueError(f"在时间范围 [{min_time}, {max_time}] 内没有有效数据点")
        
        # 提取时间范围内的 STC 矩阵部分
        stc_filtered = stc_matrix[:, time_mask]
        lim = np.max(stc_filtered)*0.6
        # 将相干性低于 0.5 的值置为 0，不参与求和
        stc_filtered = np.where(stc_filtered >= lim, stc_filtered, 0)
        
        # 沿时间轴（axis=1）求和，得到每个慢度下的总相干性
        coherence_sum = np.sum(stc_filtered, axis=1)  # shape: (len(s_axis),)
        
        # 找到最大累积相干性对应的慢度索引
        max_slowness_index = np.argmax(coherence_sum)
        best_slowness = s_axis[max_slowness_index]
        
        return 1.0 / best_slowness

    def show_STC(self, UpVelocity=8000, LowVelocity=1000, Timewindow=200, SensorSpacing=0.1524, sResolution=600,is_speed=False,have_max_value=False,cmap='viridis'):
        """
        输出STC图
        UpVelocity: 高速阈值（m/s）
        LowVelocity: 低速阈值（m/s）
        Timewindow: 时间窗长度（采样点数）
        SensorSpacing: 传感器间距（m）
        sResolution: 慢度分辨率
        """
        
        stc_matrix_flipped,sList_axis, time_axis = self.calculate_STC(UpVelocity, LowVelocity, Timewindow, SensorSpacing, sResolution)
        # plt.imshow(stc_matrix_flipped, aspect='auto', extent=[time_axis[0], time_axis[-1], sList_axis[0], sList_axis[-1]],origin='lower')
        if is_speed:
            yList = 1/sList_axis
            ylabel = '速度 (m/s)'
        else:
            yList = sList_axis
            ylabel = '慢度 (s/m)'
        mesh = plt.pcolormesh(time_axis, yList, stc_matrix_flipped, shading='auto', cmap=cmap)
        if have_max_value:
            # 获取纵轴data最大值对应坐标
            max_index = np.argmax(stc_matrix_flipped, axis=0)
            plt.plot(time_axis, yList[max_index], markersize=10,color='b')
        plt.colorbar(mesh, label='STC')
        # plt.colorbar(label='STC')
        plt.xlabel('时间/s')
        plt.ylabel(ylabel)
        plt.title('STC图')
        plt.show()

    def get_Dispersion(self, d:float, V_max:float, V_min:float, W_max:float, W_min:float, S_resolution:int=600,W_resolution:int=512):
        """
        计算频散
        d: 接收器间距（m）
        V_max: 高速阈值（m/s）
        V_min: 低速阈值（m/s）
        W_max: 高频阈值（Hz）
        W_min: 低频阈值（Hz）
        S_resolution: 慢度分辨率
        W_resolution: 频率分辨率
        returns: 频散矩阵
            out:频散矩阵
            wList:频率轴
            sList:慢度轴
        """
        def P_for_w_s(f_value, f_index, s_value, d, X):
            """
            根据图片公式 (3-5) 计算频谱相干函数 P
            公式: P(ω, s) = |Σ X_n*(ω) z^(n-1)| / sqrt(N * Σ |X_n(ω)|^2)
            其中 z = exp(-jωsd), X* 表示复共轭
            """
            N_receivers = X.shape[0]
            numerator_sum_real = 0.0 # 用于存储分子累加值 (复数)
            numerator_sum_imag = 0.0 # 用于存储分子累加值 (复数)
            denominator_power_sum = 0.0 # 用于存储分母累加值
            omega = 2.0 * np.pi * f_value # 角频率 ω = 2πf
            for n in range(N_receivers):
                X_real = np.real(X[n][f_index])
                X_imag = np.imag(X[n][f_index])
                X_conj_real = X_real # 1. 处理复共轭 X_n*(ω)
                X_conj_imag = -X_imag # 实部不变，虚部取反
                phase_angle = -omega * s_value * d * n # 2. 计算相位旋转因子 exp(-jωsd)^(n-1)
                rot_real = np.cos(phase_angle)# 计算 exp(j * phase_angle) = cos(φ) + j*sin(φ)
                rot_imag = np.sin(phase_angle)
                term_real = X_conj_real * rot_real - X_conj_imag * rot_imag# 3. 分子累加: X_conj * rotation
                term_imag = X_conj_real * rot_imag + X_conj_imag * rot_real# (a + jb) * (c + jd) = (ac - bd) + j(ad + bc)
                numerator_sum_real += term_real # 分子公式: Σ X_n*(ω) * z^(n-1)
                numerator_sum_imag += term_imag 
                denominator_power_sum += (X_real**2 + X_imag**2) # 分母公式: Σ |X_n(ω)|^2
            numerator_mag = np.sqrt(numerator_sum_real**2 + numerator_sum_imag**2)
            denominator_val = np.sqrt(N_receivers * denominator_power_sum)
            if denominator_val == 0:# 处理数值误差导致的越界 (理论上 0 <= P <= 1)
                return 0.0  
            P = numerator_mag / denominator_val
            if np.isnan(P) or P > 1.0:
                return 1.0 if np.isclose(P, 1.0) else 0.0
            return P

        def t2w(data, dt: float,goal_df:float):
            """
            将时间序列数据转换为频谱数据
            :param data: 时间数据矩阵 [n*m] [接收器，采样长度]
            :param dt: 时间间隔 (秒)
            :param N_fft: FFT 点数，默认使用 2 的整数次幂
            :return: 
                Xn: 频谱矩阵 [n*L] [接收器，频率长度]
                fList: 频率列表 (Hz) [L]
            """
            data = np.array(data)
            n_receivers, m_samples = data.shape
            fs = 1.0 / dt
            N_fft = int(2**np.ceil(np.log2(fs/goal_df)))# 确保 FFT 输入是 2 的整数次幂 同时满足 分辨率 要求
            X_full = np.fft.fft(data, n=N_fft, axis=1)
            L_half = N_fft // 2 + 1
            Xn = X_full[:, :L_half]
            fList = np.linspace(0, fs / 2, L_half)
            return Xn, fList
        ###############################################
        S_max = 1/V_min
        S_min = 1/V_max
        dt = self._Data['time'][1] - self._Data['time'][0]
        goal_df = (W_max-W_min)/W_resolution
        Xn, wList_full = t2w(self._Data["data"], dt,goal_df)
        fs = 1.0 / dt
        Nf = wList_full[1] - wList_full[0]  # 频率分辨率
        w_start_index = int(W_min/Nf)  
        w_end_index = int(W_max/Nf)    
        wList = wList_full[w_start_index:w_end_index+1]
        Xn_crop = Xn[:, w_start_index:w_end_index+1]
        sList = np.linspace(S_min, S_max, int(S_resolution))
        out = np.zeros((len(sList), len(wList)))
        for w_index in tqdm(range(len(wList))):
            w_value = wList[w_index]
            for j in range(len(sList)):
                s_value = sList[j]
                out[j][w_index] = P_for_w_s(w_value, w_index, s_value, d, Xn_crop)
        return out, wList, sList
    
    def show_Dispersion(self, d:float, V_max:float, V_min:float, W_max:float, W_min:float, S_resolution=600,W_resolution=600,is_speed=False,have_max_value=False,cmap='viridis'):
        """
        计算频散
        d: 接收器间距（m）
        V_max: 高速阈值（m/s）
        V_min: 低速阈值（m/s）
        W_max: 高频阈值（Hz）
        W_min: 低频阈值（Hz）
        S_resolution: 慢度分辨率
        W_resolution: 频率分辨率
        """
        out, wList, sList = self.get_Dispersion(d, V_max, V_min, W_max, W_min, S_resolution,W_resolution)
        if is_speed:
            yList = 1/sList
            ylabel = '速度 (m/s)'
        else:
            yList = sList
            ylabel = '慢度 (s/m)'
        mesh = plt.pcolormesh(wList, yList, out, shading='auto', cmap=cmap)
        plt.colorbar(mesh, label='相干值')
        plt.xlabel('频率 (Hz)')
        plt.ylabel(ylabel)
        plt.title('频散图')
        if have_max_value:
            # 获取纵轴data最大值对应坐标
            max_index = np.argmax(out, axis=0)
            plt.plot(wList, yList[max_index], markersize=10,color='b')
        plt.tight_layout()
        plt.show()


def read_csvForXtf(fileName,DataCutNum,timeInterval) ->list[(float,seismicData)]:
    """
    read_csvForXtf 的 Docstring
    
    :param fileName: 文件路径
    :param DataCutNum: 数据块间隔
    :param timeInterval: 时间间隔
    :return: [(深度,seismicData)]
    :rtype: list[float]
    """
    datas=pd.read_csv(fileName,header=None)
    timeList=np.arange(0,DataCutNum*timeInterval,timeInterval)
    outlist = []
    for i in range(len(datas)):
        depth = datas.iloc[i][0]
        AllData = datas.iloc[i][1:]
        #结构重组
        data = np.array(AllData).reshape(-1,DataCutNum)
        newSeismic = seismicData()
        newSeismic.setAllData(data,timeList.copy())
        outlist.append((depth, newSeismic))
    return outlist


if __name__ == '__main__':
    # 创建一个Seismic对象
    sd = seismicData(r"datas\simulation\砂岩_水_0.0.csv")
    # sd.show_Dispersion(d=0.15, V_max=4000, V_min=1000, W_max=6000, W_min=0, S_resolution=300,W_resolution=300,is_speed=False,have_max_value=True)
    sd.show_STC()

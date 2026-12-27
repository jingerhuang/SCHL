import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei'] # display Chinese
matplotlib.rcParams['axes.unicode_minus'] = False # display minus sign
from scipy.signal import find_peaks, savgol_filter, hilbert
from scipy.signal import butter, lfilter
from tqdm import tqdm
from numba import jit

# Try importing the C acceleration module (requires precompilation)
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
        Return the data at the specified time
        num: sensor index
        target_time: specified time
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
        Return the envelope of the specified sensor
        num: sensor index
        """
        data=self._Data['data'][num]
        analytic_signal = hilbert(data)
        amplitude_envelope = abs(analytic_signal)
        return amplitude_envelope
    
    def getMaxHz(self,num):
        '''
        Return the frequency corresponding to the spectral peak of the specified sensor
        '''
        fft_Hz=np.fft.fftfreq(len(self._Data['data'][0]), self._Data['time'][1]-self._Data['time'][0])
        fft_data=np.abs(np.fft.fft(self._Data['data'][num])[np.where(fft_Hz>0)])
        return fft_Hz[np.argmax(fft_data)]
    
    def getCenterFrequency(self, num):
        '''
        Return the center frequency (spectral centroid) of the specified sensor
        num: sensor index
        '''
        dt = self._Data['time'][1] - self._Data['time'][0]
        fft_freq = np.fft.fftfreq(len(self._Data['data'][num]), dt)
        fft_data = np.abs(np.fft.fft(self._Data['data'][num]))
        
        # Keep only the positive-frequency part
        positive_freq_idx = np.where(fft_freq > 0)[0]
        if len(positive_freq_idx) == 0:
            return 0.0
            
        fft_freq = fft_freq[positive_freq_idx]
        fft_data = fft_data[positive_freq_idx]
        
        # Compute the power spectrum
        power_spectrum = fft_data ** 2
        
        # Compute the center frequency (spectral centroid)
        if np.sum(power_spectrum) != 0:
            center_frequency = np.sum(fft_freq * power_spectrum) / np.sum(power_spectrum)
        else:
            center_frequency = 0.0
            
        return center_frequency

    def BandPass(self,min_Hz,max_Hz):
        """
        Band-pass filter
        min_Hz: lowest frequency
        max_Hz: highest frequency
        Returns
        a new seismicData object
        """
        # Define the band-pass filter function
        def butter_bandpass(lowcut, highcut, fs, order=5):
            nyq = 0.5 * fs
            low = lowcut / nyq
            high = highcut / nyq
            b, a = butter(order, [low, high], btype='band')
            return b, a

        def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
            # lowcut: low cutoff frequency; highcut: high cutoff frequency
            b, a = butter_bandpass(lowcut, highcut, fs, order=order)
            y = lfilter(b, a, data)
            return y
        outData=seismicData()
        outData.setTime(self._Data['time'])
        seismic_Times=self._Data['time']
        fs=1/(seismic_Times[1]-seismic_Times[0])
        for num in range(len(self._Data['data'])):
            data=self._Data['data'][num]
            data=butter_bandpass_filter(data,min_Hz,max_Hz,fs)#frequency-domain filtering
            outData.setData(data,num)
        return outData

    def show(self,haveamp=True,isStacking=False):
        # Plot waveforms with time on the horizontal axis, stacked vertically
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
        Compute STC
        UpVelocity: upper velocity bound (m/s)
        LowVelocity: lower velocity bound (m/s)
        Timewindow: time window length (samples)
        SensorSpacing: sensor spacing (m)
        sResolution: slowness resolution
        """
        if _HAS_C_ACCELERATION:
            try:
                dt = self._Data['time'][1] - self._Data['time'][0]
                data_array = np.array(self._Data['data'], dtype=np.float64)
                # Use the global function interface to avoid recreating objects and reloading the library
                stc_matrix, s_axis, t_axis = calculate_stc(
                    data_array,
                    UpVelocity=UpVelocity,
                    LowVelocity=LowVelocity,
                    Timewindow=Timewindow,
                    SensorSpacing=SensorSpacing,
                    sResolution=sResolution,
                    time_step=dt
                )
                # Flip the STC matrix to match the velocity-axis direction
                stc_matrix_flipped = np.flipud(stc_matrix)
                return stc_matrix_flipped, s_axis, t_axis
            except Exception as e:
                print(f"调用C加速库失败: {e}，回退到Python实现")
        
        # --- Original Python implementation ---
        S_scale = 10000
        # Slowness range (s/m)
        sList = np.linspace(S_scale/UpVelocity, S_scale/LowVelocity, sResolution, dtype=np.float64)
        print(f"慢度范围：{sList[0]/S_scale:.2f} - {sList[-1]/S_scale:.2f} s/m")
        # Time range (sample indices)
        tList = np.arange(0, len(self._Data['time']) - Timewindow, 1).astype(int)
        stc_matrix = np.zeros((sResolution, len(tList)), dtype=np.float64)
        
        dt = self._Data['time'][1] - self._Data['time'][0]  # time step
        N = len(self._Data['data'])  # number of receivers
        SenDt = SensorSpacing / dt  # sensor spacing / time step (used for slowness conversion)
        DataArray = np.array(self._Data['data'], dtype=np.float64)  # shape should be (N, T)
        print(f"输入数据形状为 {DataArray.shape}")

        

        def STC_Count(s, T_start):
            """
            Compute coherence for a given slowness s and time start T_start
            """
            try:
                # Compute the start-time index for each receiver
                delays = (np.arange(N) * SenDt * s / S_scale + T_start).astype(int)
                # Boundary check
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

        # Loop over all slownesses and time points
        for i in tqdm(range(len(sList)), desc="计算STC"):
            for t in tList:
                stc_matrix[i, t] = STC_Count(sList[i], t)
        
        # Return the STC matrix and axis information
        sList_axis = sList / S_scale  # slowness axis
        time_axis = tList * dt       # time axis
        stc_matrix_flipped = np.flipud(stc_matrix)  # flip the matrix to match the velocity-axis direction
        return stc_matrix_flipped, sList_axis, time_axis
    def get_dominant_velocity(self, UpVelocity=8000, LowVelocity=1000, Timewindow=200, SensorSpacing=0.1524, sResolution=600, min_time=0.0, max_time=0.006):
        """
        Extract the most likely wave velocity from the STC result.

        Parameters:
            UpVelocity: upper velocity bound (m/s)
            LowVelocity: lower velocity bound (m/s)
            Timewindow: time window length (samples)
            SensorSpacing: sensor spacing (m)
            sResolution: slowness resolution
            min_time: minimum time (s), default 0.0
            max_time: maximum time (s), default 0.006

        Returns:
            float: most likely wave velocity (m/s)
        """
        stc_matrix, s_axis, t_axis = self.calculate_STC(UpVelocity, LowVelocity, Timewindow, SensorSpacing, sResolution)
        if np.any(s_axis <= 0):
            raise ValueError("慢度轴 s_axis 必须全为正数（单位：s/m）")
        
        # Filter time indices by the time range
        time_mask = (t_axis >= min_time) & (t_axis <= max_time)
        if not np.any(time_mask):
            raise ValueError(f"在时间范围 [{min_time}, {max_time}] 内没有有效数据点")
        
        # Extract the STC matrix portion within the time range
        stc_filtered = stc_matrix[:, time_mask]
        lim = np.max(stc_filtered)*0.6
        # Set values below the coherence threshold to 0 so they do not contribute to the sum
        stc_filtered = np.where(stc_filtered >= lim, stc_filtered, 0)
        
        # Sum along the time axis (axis=1) to get the total coherence for each slowness
        coherence_sum = np.sum(stc_filtered, axis=1)  # shape: (len(s_axis),)
        
        # Find the slowness index with the maximum cumulative coherence
        max_slowness_index = np.argmax(coherence_sum)
        best_slowness = s_axis[max_slowness_index]
        
        return 1.0 / best_slowness

    def show_STC(self, UpVelocity=8000, LowVelocity=1000, Timewindow=200, SensorSpacing=0.1524, sResolution=600,is_speed=False,have_max_value=False,cmap='viridis'):
        """
        Plot the STC map
        UpVelocity: upper velocity bound (m/s)
        LowVelocity: lower velocity bound (m/s)
        Timewindow: time window length (samples)
        SensorSpacing: sensor spacing (m)
        sResolution: slowness resolution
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
            # Get the y-axis coordinate corresponding to the data maximum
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
        Compute dispersion
        d: receiver spacing (m)
        V_max: upper velocity bound (m/s)
        V_min: lower velocity bound (m/s)
        W_max: upper frequency bound (Hz)
        W_min: lower frequency bound (Hz)
        S_resolution: slowness resolution
        W_resolution: frequency resolution
        returns: dispersion matrix
            out: dispersion matrix
            wList: frequency axis
            sList: slowness axis
        """
        def P_for_w_s(f_value, f_index, s_value, d, X):
            """
            Compute the spectral coherence function P from equation (3-5) in the figure
            Formula: P(ω, s) = |Σ X_n*(ω) z^(n-1)| / sqrt(N * Σ |X_n(ω)|^2)
            where z = exp(-jωsd) and X* denotes the complex conjugate
            """
            N_receivers = X.shape[0]
            numerator_sum_real = 0.0 # used to store the numerator accumulation (complex)
            numerator_sum_imag = 0.0 # used to store the numerator accumulation (complex)
            denominator_power_sum = 0.0 # used to store the denominator accumulation
            omega = 2.0 * np.pi * f_value # angular frequency ω = 2πf
            for n in range(N_receivers):
                X_real = np.real(X[n][f_index])
                X_imag = np.imag(X[n][f_index])
                X_conj_real = X_real # 1. Handle the complex conjugate X_n*(ω)
                X_conj_imag = -X_imag # real part unchanged, imaginary part negated
                phase_angle = -omega * s_value * d * n # 2. Compute the phase rotation factor exp(-jωsd)^(n-1)
                rot_real = np.cos(phase_angle)# compute exp(j * phase_angle) = cos(φ) + j*sin(φ)
                rot_imag = np.sin(phase_angle)
                term_real = X_conj_real * rot_real - X_conj_imag * rot_imag# 3. Accumulate the numerator: X_conj * rotation
                term_imag = X_conj_real * rot_imag + X_conj_imag * rot_real# (a + jb) * (c + jd) = (ac - bd) + j(ad + bc)
                numerator_sum_real += term_real # numerator formula: Σ X_n*(ω) * z^(n-1)
                numerator_sum_imag += term_imag 
                denominator_power_sum += (X_real**2 + X_imag**2) # denominator formula: Σ |X_n(ω)|^2
            numerator_mag = np.sqrt(numerator_sum_real**2 + numerator_sum_imag**2)
            denominator_val = np.sqrt(N_receivers * denominator_power_sum)
            if denominator_val == 0:# handle out-of-range values caused by numerical error (theoretically 0 <= P <= 1)
                return 0.0  
            P = numerator_mag / denominator_val
            if np.isnan(P) or P > 1.0:
                return 1.0 if np.isclose(P, 1.0) else 0.0
            return P

        def t2w(data, dt: float,goal_df:float):
            """
            Convert time-series data to spectral data
            :param data: time-domain data matrix [n*m] [receivers, sample length]
            :param dt: time interval (s)
            :param N_fft: number of FFT points; uses a power of two by default
            :return: 
                Xn: spectral matrix [n*L] [receivers, frequency length]
                fList: frequency list (Hz) [L]
            """
            data = np.array(data)
            n_receivers, m_samples = data.shape
            fs = 1.0 / dt
            N_fft = int(2**np.ceil(np.log2(fs/goal_df)))# ensure the FFT input is a power of two while meeting the resolution requirement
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
        Nf = wList_full[1] - wList_full[0]  # frequency resolution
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
        Compute dispersion
        d: receiver spacing (m)
        V_max: upper velocity bound (m/s)
        V_min: lower velocity bound (m/s)
        W_max: upper frequency bound (Hz)
        W_min: lower frequency bound (Hz)
        S_resolution: slowness resolution
        W_resolution: frequency resolution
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
            # Get the y-axis coordinate corresponding to the data maximum
            max_index = np.argmax(out, axis=0)
            plt.plot(wList, yList[max_index], markersize=10,color='b')
        plt.tight_layout()
        plt.show()


def read_csvForXtf(fileName,DataCutNum,timeInterval) ->list[(float,seismicData)]:
    """
    Docstring for read_csvForXtf
    
    :param fileName: file path
    :param DataCutNum: data block interval
    :param timeInterval: time interval
    :return: [(depth, seismicData)]
    :rtype: list[float]
    """
    datas=pd.read_csv(fileName,header=None)
    timeList=np.arange(0,DataCutNum*timeInterval,timeInterval)
    outlist = []
    for i in range(len(datas)):
        depth = datas.iloc[i][0]
        AllData = datas.iloc[i][1:]
        # Restructure the data
        data = np.array(AllData).reshape(-1,DataCutNum)
        newSeismic = seismicData()
        newSeismic.setAllData(data,timeList.copy())
        outlist.append((depth, newSeismic))
    return outlist


if __name__ == '__main__':
    # Create a seismicData object
    sd = seismicData(r"data\simulation\砂岩_水_0.0.csv")
    # sd.show_Dispersion(d=0.15, V_max=4000, V_min=1000, W_max=6000, W_min=0, S_resolution=300,W_resolution=300,is_speed=False,have_max_value=True)
    sd.show_STC()

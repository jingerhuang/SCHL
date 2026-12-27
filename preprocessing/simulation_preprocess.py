import numpy as np
import pandas as pd
from scipy.interpolate import interp1d, RegularGridInterpolator

import os
import sys
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from seismic.seismic_class import seismicData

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

class SDClass:
    def __init__(self, path):
        allDatas = pd.read_csv(path)
        
        # Get the original time axis and data
        time_original = allDatas.iloc[:, 0].values  # The first column is time
        
        # Compute the original total duration (dynamically, not hard-coded)
        original_duration = time_original[-1] - time_original[0]

        # Compute the total encoded length after scaling
        target_len = 400
        target_time = 0.0144
        Scaling_size = int(original_duration * target_len / target_time)

        # Initialize the output data 8x400
        outData = np.zeros((8, 400))
        
        # Interpolate and resample for each receiver
        for i in range(8):
            data = allDatas.iloc[:, i+1].values  # Column i+1 holds the data of receiver i
            scaling_data = resize_1d_array(data, Scaling_size)
            if Scaling_size > target_len:
                outData[i, :] = scaling_data[:target_len]
            else:
                outData[i, :Scaling_size] = scaling_data

        # Normalize
        max_val = np.max(np.abs(outData))
        if max_val > 0:
            outData = outData / max_val
        
        self.data = outData

def main():
    for file in tqdm(os.listdir(r'..\data\simulation'), desc='Processing files', unit='file'):
        if file.endswith('.csv'):
            newData = SDClass(os.path.join(r'..\data\simulation', file))
            dirName = os.path.join(r'..\data\preprocess\simulation', file[:-8])
            os.makedirs(dirName, exist_ok=True)
            np.save(os.path.join(dirName, file[:-4] + '.npy'), newData.data)

if __name__ == "__main__":
    # newData = SDClass(r'..\data\simulation\白云岩_石油_0.3.csv')
    # sd = seismicData()
    # sd.setTime(np.linspace(0, 0.0144, 400))
    # for i in range(8):
    #     sd.setData(newData.data[i], i)
    # sd.show()
    # seismicData(r'..\data\simulation\白云岩_石油_0.3.csv').show()
    main()

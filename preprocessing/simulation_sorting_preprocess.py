import os
import sys
import numpy as np
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

def main():
    for dirName in tqdm(os.listdir(r'..\data\preprocess\simulation'), desc='Processing directories', unit='dir'):
        dirPath = os.path.join(r'..\data\preprocess\simulation', dirName)
        if os.path.isdir(dirPath):
            fileList = [f for f in os.listdir(dirPath) if f.endswith('.npy')]
            fileNum= [float(f[-7:-4]) for f in fileList]
            for i in range(len(fileList)):
                for j in range(len(fileList)-i-1):
                    if fileNum[j] > fileNum[j+1]:
                        fileList[j], fileList[j+1] = fileList[j+1], fileList[j]
                        fileNum[j], fileNum[j+1] = fileNum[j+1], fileNum[j]
            outData:list[np.ndarray,np.ndarray,float] = []
            # Fractured samples: pair different saturations (low -> high), label=1
            for i in range(len(fileList)):
                for j in range(i+1, len(fileList)):
                    outData.append([np.load(os.path.join(dirPath, fileList[i])), np.load(os.path.join(dirPath, fileList[j])), 1])
            # Non-fractured samples: use the same data before and after (no change), label=0
            for i in range(len(fileList)):
                data = np.load(os.path.join(dirPath, fileList[i]))
                outData.append([data, data, 0])
            np.save(os.path.join(r'..\data\preprocess\simulation_sorting', dirName), np.array(outData, dtype=object), allow_pickle=True)

if __name__ == "__main__":
    main()

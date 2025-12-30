import librosa as lr 
import numpy as np
import os
def extraction(audio):
    y, sr = lr.load(audio,sr = 8000)
    mfcc = lr.feature.mfcc(y=y ,sr=sr,n_mfcc = 13)
    return mfcc
def dataset():
    X= []
    y = []
    for audio in os.listdir("D:/PK/cp"):
        feature = extraction("D:/PK/cp" + audio)
        X.append(feature)
        y.append(1)
    for audio in os.listdir("D:/PK/imposter"):
        feature = extraction("D:/PK/imposter" + audio)
        X.append(feature)
        y.append(0)
    return np.array(X), np.array(y)

if __name__ == "__main__":
    dataset()
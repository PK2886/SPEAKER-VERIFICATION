import librosa as lr 
import numpy as np
def extraction(audio):
    y, sr = lr.load(audio,sr = 8000)
    mfcc = lr.feature.mfcc(y=y ,sr=sr,n_mfcc = 13)
    return mfcc
    
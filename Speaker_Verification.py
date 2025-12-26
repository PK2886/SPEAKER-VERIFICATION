#Acquiring speech
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav

sr = 8000
seconds = 4
frames = seconds*sr
def record_audio():
    print("Speak now...")
    audio = sd.rec(frames,sr,channels=1)
    sd.wait()
    wav.write("audio.wav", sr, audio)
    print("Recording done\n")

#feature extraction
import librosa as lr 
import numpy as np
def extraction(audio):
    y, sr = lr.load(audio,sr = 8000)
    mfcc = lr.feature.mfcc(y=y ,sr=sr,n_mfcc = 13)
    return mfcc
    
#Classification
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
X, y = dataset()
scaler = StandardScaler()
X = scaler.fit_transform(X)
model = SVC(kernel='rbf', probability=True)
model.fit(X, y)
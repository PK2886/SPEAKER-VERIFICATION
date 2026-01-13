import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import librosa as lr 
import os
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

sr = 8000
seconds = 4
frames = seconds*sr

#Recording audio

def record_audio(filename):
    print("Speak now...")
    audio = sd.rec(frames,sr,channels=1)
    sd.wait()
    wav.write(filename, sr, audio)
    print("Recording done\n")

#feature extraction

def extraction(file):
    y, sr = lr.load(file,sr = 8000)
    mfcc = lr.feature.mfcc(y=y ,sr=sr,n_mfcc = 13)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    return np.hstack((mfcc_mean, mfcc_std))

#Dataset

def dataset():
    print("datset loading...")
    X= []
    y = []
    #Dataset for correct person
    for audio in os.listdir("Dataset/Correct_Person"):
        feature = extraction("Dataset/Correct_Person/" + audio)
        X.append(feature)
        y.append(1)
    #Dataset for imposter
    for audio in os.listdir("Dataset/imposter"):
        feature = extraction("Dataset/imposter/" + audio)
        X.append(feature)
        y.append(0)
    return np.array(X), np.array(y)

#Classification
print("training model...")
X, y = dataset()
scaler = StandardScaler()
X = scaler.fit_transform(X)
model = SVC(kernel='rbf', probability=True)
model.fit(X, y)

#Testing
while 1 :
    print("testing starts here...")
    record_audio("test.wav")
    test_feature = extraction("test.wav")
    test_feature = scaler.transform([test_feature])
    prediction = model.predict(test_feature)
    score = model.predict_proba(test_feature)
    print(f"Prediction: {prediction[0]}, Score: {score[0][1]:.2f}")
    if prediction[0] == 1 and score[0][1] >= 0.7:
        print("Verified\n")
    else:
        print("Imposter\n")
    choise = input("Do you want to continue? (y/n): ")
    if choise.lower() != 'y':
        break
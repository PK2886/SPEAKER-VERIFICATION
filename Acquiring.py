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
if __name__ == "__main__":
    record_audio()
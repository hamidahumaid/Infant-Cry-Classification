import numpy as np
import librosa
import streamlit as st
from tensorflow import keras

#Settings (same as the notebook)
SR = 8000
DURATION = 7
CLASSES = ["belly_pain", "burping", "discomfort", "hungry", "tired"]

#Load the trained model once
@st.cache_resource
def load_model():
    return keras.models.load_model("cry_model.keras")

model = load_model()

#Convert a signal into a log-Mel spectrogram (same function as the notebook)
def get_mel(signal, n_mels):
    mel = librosa.feature.melspectrogram(y=signal, sr=SR, n_fft=1024, hop_length=256, n_mels=n_mels)
    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel - mel.mean()) / (mel.std() + 1e-6)
    return mel.T

#User interface
st.title("Infant Cry Reason Classification")
st.write("Upload a recording of an infant cry (.wav) to get the most likely reason.")

file = st.file_uploader("Cry recording", type=["wav"])

if file is not None:
    st.audio(file)

    # prepare the clip in the same way as the training data
    file.seek(0)
    signal, _ = librosa.load(file, sr=SR)
    signal = librosa.util.fix_length(signal, size=SR * DURATION)
    mel = get_mel(signal, model.input_shape[2])
    mel = mel.reshape(1, mel.shape[0], mel.shape[1], 1)

    # predict
    probs = model.predict(mel, verbose=0)[0]
    st.subheader(f"Predicted reason: {CLASSES[np.argmax(probs)]}")
    for name, p in zip(CLASSES, probs):
        st.progress(float(p), text=f"{name}: {p:.1%}")

    st.caption("This result is a suggestion only, not a medical diagnosis.")

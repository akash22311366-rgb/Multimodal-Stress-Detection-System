import streamlit as st
import sounddevice as sd
import wavio
from Audio_Model import audio_model
from Video_Model import video_model
from Text_Model import text_model

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Unified Multimodal Stress Detection",
    layout="wide"
)

st.title("Unified Multimodal Stress Detection System")
st.markdown("### Detect stress levels using Audio, Video, and Text inputs combined!")

# ---------------- SIDEBAR ----------------
st.sidebar.header("Settings")
duration = st.sidebar.slider("Audio Recording Duration (seconds)", 3, 10, 5)

# ---------------- AUDIO RECORD ----------------
def record_audio(duration=5, filename="temp_audio.wav"):
    fs = 44100
    st.info(f"Recording for {duration} seconds... Speak now!")

    recording = sd.rec(int(duration * fs), samplerate=fs, channels=2)
    sd.wait()

    wavio.write(filename, recording, fs, sampwidth=2)
    st.success("Recording saved successfully!")
    return filename

# ---------------- LOAD AUDIO MODEL ----------------
@st.cache_resource
def load_audio_assets():
    try:
        model, scaler, encoder = audio_model.load_trained_model()
        return model, scaler, encoder
    except:
        return None, None, None

# ---------------- LAYOUT ----------------
col1, col2, col3 = st.columns(3)

# ==================================================
# AUDIO SECTION
# ==================================================
with col1:
    st.subheader("Audio-Based Detection")

    if st.button("Record Live Audio"):
        try:
            audio_file = record_audio(duration)

            with st.spinner("Analyzing audio..."):
                model, scaler, encoder = load_audio_assets()

                if model is None:
                    st.error("Audio model files not found.")
                else:
                    audio_score, emotion, stress, depression = (
                        audio_model.predict_stress_level(
                            audio_file, model, scaler, encoder
                        )
                    )

                    st.success("Audio analysis complete!")
                    st.write(f"**Emotion:** {emotion}")
                    st.write(f"**Stress Level:** {stress}")
                    st.write(f"**Depression Indicator:** {depression}")

        except Exception as e:
            st.error(f"Audio Error: {e}")

# ==================================================
# VIDEO SECTION
# ==================================================
with col2:
    st.subheader("Video-Based Detection")

    if st.button("Start Webcam Analysis"):
        try:
            with st.spinner("Starting webcam..."):
                score, stress = video_model.run_improved_detection()

            st.success("Video analysis complete!")
            st.write(f"**Stress Score:** {score:.2f}")
            st.write(f"**Detected Stress:** {stress}")

        except Exception as e:
            st.error(f"Video Error: {e}")

# ==================================================
# TEXT SECTION
# ==================================================
with col3:
    st.subheader("Text-Based Detection")

    user_input = st.text_input("How are you feeling right now?")

    if st.button("Analyze Text"):
        if user_input.strip() == "":
            st.warning("Please enter text first.")
        else:
            try:
                with st.spinner("Analyzing text..."):
                    emotion, stress, depression, score = (
                        text_model.predict_text_stress(user_input)
                    )

                st.success("Text analysis complete!")
                st.write(f"**Emotion:** {emotion}")
                st.write(f"**Stress Level:** {stress}")
                st.write(f"**Depression Indicator:** {depression}")

            except Exception as e:
                st.error(f"Text Error: {e}")
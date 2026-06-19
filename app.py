import os
import time
import warnings
import requests

import streamlit as st
from dotenv import find_dotenv, load_dotenv
from transformers import pipeline
from gtts import gTTS

# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="Using a slow image processor")

# Load environment variables
load_dotenv(find_dotenv())

HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN")


# ------------------ Progress Bar ------------------
def progress_bar(amount_of_time: int) -> None:
    progress_text = "Generating magic with AI models... ✨"
    my_bar = st.progress(0, text=progress_text)

    for percent_complete in range(amount_of_time):
        time.sleep(0.028)
        my_bar.progress(percent_complete + 1, text=progress_text)
    time.sleep(0.4)
    my_bar.empty()


# ------------------ Image → Text ------------------
def generate_text_from_image(image_path: str) -> str:
    try:
        image_to_text = pipeline(
            "image-to-text",
            model="Salesforce/blip-image-captioning-base",
            use_fast=True
        )
        result = image_to_text(image_path)
        caption = result[0]["generated_text"].strip()
        print(f"CAPTION: {caption}")
        return caption
    except Exception as e:
        st.error(f"Error analyzing image: {e}")
        return "A beautiful scene captured in the image."


# ------------------ Text → Story (Llama via HF Router API) ------------------
def generate_story_from_text(scenario: str) -> str:
    """
    Uses meta-llama/Llama-3.1-8B-Instruct via the NEW HF router endpoint.
    Free with a Hugging Face account token (free tier gives monthly credits).
    New URL format: https://router.huggingface.co/v1/chat/completions
    """

    if not HUGGINGFACE_TOKEN:
        st.error("❌ HUGGINGFACE_TOKEN not found in your .env file. Please add it.")
        return "Could not generate story — missing Hugging Face token."

    API_URL = "https://router.huggingface.co/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {HUGGINGFACE_TOKEN}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a creative short story writer. "
                    "Write vivid, emotional, human stories in 3-4 sentences (60-80 words). "
                    "Every story must have a clear beginning, a feeling or small conflict, and a satisfying end. "
                    "Never repeat the scene description word for word. "
                    "Output ONLY the story — no title, no label, no commentary."
                )
            },
            {
                "role": "user",
                "content": f"Write a short story based on this scene: {scenario}"
            }
        ],
        "max_tokens": 180,
        "temperature": 0.88,
        "top_p": 0.92
    }

    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=60)

        if response.status_code == 200:
            result = response.json()
            story = result["choices"][0]["message"]["content"].strip()
            story = story.strip('"').strip("'").strip()
            print(f"STORY: {story}")
            return story

        elif response.status_code == 503:
            st.warning("⏳ HF servers are busy. Retrying in 15 seconds...")
            time.sleep(15)
            # One retry
            response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
            if response.status_code == 200:
                result = response.json()
                story = result["choices"][0]["message"]["content"].strip()
                return story.strip('"').strip("'").strip()

        elif response.status_code == 401:
            st.error("❌ Invalid Hugging Face token. Check your .env file — the key should be HUGGINGFACE_TOKEN=hf_xxxx")
        elif response.status_code == 402:
            st.error("❌ Your free HF credits are exhausted. Visit huggingface.co/settings/billing to check.")
        else:
            st.error(f"HF API error {response.status_code}: {response.text}")

        return "The scene unfolded quietly, each moment holding a small but meaningful story within it."

    except requests.exceptions.Timeout:
        st.warning("⚠️ Request timed out. Hugging Face servers may be busy. Try again in a moment.")
        return "A moment frozen in time, rich with untold stories waiting to be heard."
    except Exception as e:
        st.error(f"Story generation failed: {e}")
        return "A meaningful moment unfolds, telling a quiet yet beautiful story."


# ------------------ Text → Audio ------------------
def generate_speech_from_text(text: str) -> str:
    try:
        audio_file = "generated_audio.mp3"
        clean_text = text.replace("...", ". ").strip()

        tts = gTTS(text=clean_text, lang='en', slow=False)
        tts.save(audio_file)
        return audio_file
    except Exception as e:
        st.error(f"Audio generation failed: {e}")
        return None


# ------------------ MAIN APP ------------------
def main() -> None:
    st.set_page_config(
        page_title="Image to Story",
        page_icon="🖼️",
        layout="centered",
        initial_sidebar_state="collapsed"
    )

    # ------------------ ADVANCED UI CSS ------------------
    st.markdown("""
    <style>
    /* Background gradient */
    .stApp {
        background: linear-gradient(135deg, #0f172a, #020617);
        color: white;
    }

    /* Center container */
    .main > div {
        max-width: 750px;
        margin: auto;
        animation: fadeIn 0.8s ease-in-out;
    }

    /* Title */
    h1 {
        text-align: center;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        color: #cbd5f5;
        font-size: 1.15rem;
        margin-bottom: 1.5rem;
    }

    /* Glow line */
    .divider {
        width: 60px;
        height: 4px;
        margin: 10px auto 25px auto;
        border-radius: 10px;
        background: linear-gradient(90deg, #a78bfa, #38bdf8);
    }

    /* Info card */
    .info-box {
        background: rgba(59,130,246,0.15);
        border: 1px solid rgba(59,130,246,0.3);
        padding: 16px;
        border-radius: 14px;
        text-align: center;
        color: #93c5fd;
        margin-bottom: 25px;
    }

    /* Upload box */
    .upload-box {
        border: 1px dashed #334155;
        border-radius: 16px;
        padding: 30px;
        text-align: center;
        background: rgba(255,255,255,0.02);
        transition: 0.3s;
    }

    .upload-box:hover {
        border-color: #6366f1;
        background: rgba(99,102,241,0.05);
    }

    /* Button */
    .stButton>button {
        background: linear-gradient(90deg, #6366f1, #3b82f6);
        color: white;
        border-radius: 10px;
        padding: 10px 18px;
        border: none;
        font-weight: 500;
    }

    .stButton>button:hover {
        opacity: 0.9;
    }

    /* Fade animation */
    @keyframes fadeIn {
        from {opacity: 0; transform: translateY(10px);}
        to {opacity: 1; transform: translateY(0);}
    }
    </style>
    """, unsafe_allow_html=True)

    # ------------------ HEADER ------------------
    st.markdown("<h1>Vision to Speech AI</h1>", unsafe_allow_html=True)

    st.markdown(
        "<p class='subtitle'><em>Transform any image into a beautifully narrated short story.</em></p>",
        unsafe_allow_html=True
    )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    # ------------------ INFO BOX ------------------
    st.markdown("""
    <div class="info-box">
    🤖 Story powered by <b>Llama-3.1-8B-Instruct</b> (free via Hugging Face)
    </div>
    """, unsafe_allow_html=True)

    # ------------------ UPLOAD ------------------
    st.markdown("### 📤 Upload your image")

    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

    # ------------------ IF FILE ------------------
    if uploaded_file is not None:
        temp_path = uploaded_file.name
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.markdown("### 📸 Uploaded Image")
        st.image(uploaded_file, use_container_width=True)

        progress_bar(100)

        with st.spinner("🔍 Analyzing the image..."):
            scenario = generate_text_from_image(temp_path)

        with st.spinner("✍️ Crafting story..."):
            story = generate_story_from_text(scenario)

        with st.spinner("🎙️ Generating narration..."):
            audio_file = generate_speech_from_text(story)

        col1, col2 = st.columns(2)

        with col1:
            with st.expander("📝 Image Description", expanded=True):
                st.write(scenario)

        with col2:
            with st.expander("📖 Generated Story", expanded=True):
                st.write(story)

        if audio_file and os.path.exists(audio_file):
            st.markdown("### 🎧 Audio Narration")
            st.audio(audio_file)

            with open(audio_file, "rb") as f:
                st.download_button(
                    "⬇️ Download Audio",
                    f,
                    file_name="story.mp3",
                    mime="audio/mp3",
                    use_container_width=True
                )

    # ------------------ EMPTY STATE ------------------
    else:
        st.markdown("""
            <div style='text-align:center; margin-top:60px; color:#9ca3af;'>
                <h2>Upload an image to begin</h2>
                <p>AI will generate a short story and narrate it for you ✨</p>
            </div>
            """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

#.\venv\Scripts\activate
#streamlit run app.py
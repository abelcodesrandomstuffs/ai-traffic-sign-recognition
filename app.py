import streamlit as st
import tempfile
import os
from PIL import Image
import cv2

from src.predict import predict_image, predict_video, SIGN_MEANINGS
from src.voice_assistant import speak
from src.ai_explanation import get_sign_explanation
from src.utils import draw_prediction_box, format_sign_name, pil_to_cv2, cv2_to_pil

# ── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide"
)

# ── Custom CSS ───────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .sign-box {
        background: linear-gradient(135deg, #1e2130, #2d3250);
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        border-left: 5px solid #e63946;
    }
    .confidence-bar {
        background: #e63946;
        height: 8px;
        border-radius: 4px;
    }
    .ai-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-radius: 12px;
        padding: 20px;
        border-left: 5px solid #4cc9f0;
        margin: 10px 0;
    }
    .metric-card {
        background: #1e2130;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────
st.markdown("# 🚦 AI Traffic Sign Recognition")
st.markdown("### Driver Assistance System — Powered by MobileNetV2 + Gemini AI")
st.divider()

# ── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.image(..., use_container_width=True) if False else None
    st.markdown("## ⚙️ Settings")
    enable_voice = st.toggle("🔊 Voice Guidance", value=True)
    enable_ai = st.toggle("🤖 Gemini AI Explanation", value=True)
    st.divider()
    st.markdown("## 📋 Supported Signs")
    st.markdown("🔴 **Stop**")
    st.markdown("⛔ **No Entry**")
    st.markdown("🚶 **Pedestrian Crossing**")
    st.divider()
    st.markdown("## 📊 Model Info")
    st.markdown("- **Architecture:** MobileNetV2")
    st.markdown("- **Classes:** 3")
    st.markdown("- **Input Size:** 224×224")
    st.markdown("- **Framework:** TensorFlow/Keras")

# ── Mode Tabs ────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🖼️ Image Upload", "🎥 Video Upload", "📷 Live Webcam"])


# ════════════════════════════════════════════════════════
# TAB 1 — IMAGE
# ════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Upload a Traffic Sign Image")
    uploaded_file = st.file_uploader(
        "Choose an image", type=["jpg", "jpeg", "png", "bmp"],
        key="img_uploader"
    )

    if uploaded_file:
        col1, col2 = st.columns(2)

        pil_image = Image.open(uploaded_file).convert("RGB")

        with col1:
            st.markdown("**Original Image**")
            st.image(
                pil_image,
                use_container_width=True
            )

        # Run prediction
        with st.spinner("🔍 Analysing sign..."):
            class_name, confidence, meaning = predict_image(pil_image)

        # Draw box on image
        cv2_img = pil_to_cv2(pil_image)
        annotated = draw_prediction_box(cv2_img, class_name, confidence)
        annotated_pil = cv2_to_pil(annotated)

        with col2:
            st.markdown("**Detected Sign**")
            st.image(
                annotated_pil,
                use_container_width=True
            )

        # Result card
        st.markdown(f"""
        <div class="sign-box">
            <h2>🪧 {format_sign_name(class_name)}</h2>
            <p style="font-size:16px; color:#aaa;">{meaning}</p>
            <p><strong>Confidence:</strong> {confidence:.1f}%</p>
            <div style="background:#333; border-radius:4px; height:8px;">
                <div class="confidence-bar" style="width:{confidence:.0f}%;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Voice
        if enable_voice:
            speak(f"Traffic sign detected: {format_sign_name(class_name)}. {meaning}")
            st.success("🔊 Voice guidance sent!")

        # Gemini AI
        if enable_ai:
            with st.spinner("🤖 Getting AI explanation from Gemini..."):
                explanation = get_sign_explanation(class_name, confidence)

            st.markdown(f"""
            <div class="ai-box">
                <h3>🤖 Gemini AI Explanation</h3>
                <p><strong>📖 Meaning:</strong> {explanation['meaning']}</p>
                <p><strong>⚠️ Importance:</strong> {explanation['importance']}</p>
                <p><strong>🚗 Recommended Action:</strong> {explanation['action']}</p>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════
# TAB 2 — VIDEO
# ════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Upload a Traffic Sign Video")
    video_file = st.file_uploader(
        "Choose a video", type=["mp4", "avi", "mov"],
        key="vid_uploader"
    )

    if video_file:
        # Save uploaded video to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(video_file.read())
            tmp_path = tmp.name

        output_path = tmp_path.replace(".mp4", "_annotated.avi")

        st.video(tmp_path)
        st.info("⏳ Click below to run detection on this video.")

        if st.button("🔍 Analyse Video", key="analyse_video"):
            with st.spinner("Processing video — this may take a moment..."):
                results = predict_video(tmp_path, output_path=output_path, frame_skip=10)

            st.success(f"✅ Done! Processed {len(results)} sampled frames.")

            # Summary table
            st.markdown("### 📊 Detection Summary")
            if results:
                from collections import Counter
                counts = Counter([r[1] for r in results])
                for sign, count in counts.most_common():
                    st.markdown(f"- **{format_sign_name(sign)}** — detected in {count} frames")

                # Most common sign overall
                top_sign = counts.most_common(1)[0][0]
                top_conf = max(r[2] for r in results if r[1] == top_sign)

                st.markdown(f"""
                <div class="sign-box">
                    <h3>🏆 Dominant Sign: {format_sign_name(top_sign)}</h3>
                    <p>{SIGN_MEANINGS[top_sign]}</p>
                </div>
                """, unsafe_allow_html=True)

                if enable_voice:
                    speak(f"Video analysis complete. Most detected sign: {format_sign_name(top_sign)}")

                if enable_ai:
                    with st.spinner("🤖 Getting AI explanation..."):
                        explanation = get_sign_explanation(top_sign, top_conf)
                    st.markdown(f"""
                    <div class="ai-box">
                        <h3>🤖 Gemini AI Explanation</h3>
                        <p><strong>📖 Meaning:</strong> {explanation['meaning']}</p>
                        <p><strong>⚠️ Importance:</strong> {explanation['importance']}</p>
                        <p><strong>🚗 Action:</strong> {explanation['action']}</p>
                    </div>
                    """, unsafe_allow_html=True)

            # Download annotated video
            if os.path.exists(output_path):
                with open(output_path, "rb") as f:
                    st.download_button(
                        "⬇️ Download Annotated Video",
                        f, file_name="annotated_output.avi"
                    )

        # Cleanup
        os.unlink(tmp_path) if os.path.exists(tmp_path) and not video_file else None


# ════════════════════════════════════════════════════════
# TAB 3 — WEBCAM
# ════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📷 Live Webcam Detection")
    st.info("Click **Start** to open your webcam. Hold a traffic sign image in front of the camera.")

    col1, col2 = st.columns(2)
    start_btn = col1.button("▶️ Start Webcam", key="start_cam")
    stop_btn  = col2.button("⏹️ Stop Webcam",  key="stop_cam")

    FRAME_WINDOW = st.empty()
    result_placeholder = st.empty()

    if start_btn:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.error("❌ Could not open webcam. Check your camera permissions.")
        else:
            last_spoken = ""
            frame_count = 0

            while not stop_btn:
                ret, frame = cap.read()
                if not ret:
                    st.error("❌ Failed to read from webcam.")
                    break

                # Predict every 10 frames
                if frame_count % 10 == 0:
                    pil_frame = cv2_to_pil(frame)
                    class_name, confidence, meaning = predict_image(pil_frame)

                    annotated = draw_prediction_box(frame, class_name, confidence)

                    # Voice — only speak when sign changes
                    if enable_voice and class_name != last_spoken:
                        speak(f"{format_sign_name(class_name)}. {meaning}")
                        last_spoken = class_name

                    result_placeholder.markdown(f"""
                    <div class="sign-box">
                        <h3>🪧 {format_sign_name(class_name)} — {confidence:.1f}%</h3>
                        <p>{meaning}</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    annotated = frame

                # Show frame in Streamlit
                FRAME_WINDOW.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    channels="RGB", use_container_width=True
                )
                frame_count += 1

            cap.release()
            st.success("📷 Webcam stopped.")
import gradio as gr
import cv2
import numpy as np
import time
from deepface import DeepFace

# Custom CSS focused on mobile-first responsiveness and beautiful UI
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Inter:wght@300;500;700&display=swap');

:root {
    --bg-color: #0b0f19;
    --card-bg: rgba(20, 25, 35, 0.75);
    --border-color: rgba(45, 55, 75, 0.8);
    --accent-color: #00e5ff;
    --text-primary: #e2e8f0;
}

/* Global resets for mobile first */
body, .gradio-container {
    background-color: var(--bg-color) !important;
    font-family: 'Inter', sans-serif !important;
    color: var(--text-primary) !important;
    padding: 0 !important;
    margin: 0 !important;
}

.gradio-container {
    max-width: 100% !important;
    padding: 10px !important;
}

/* Center all content cleanly */
.main-wrapper {
    display: flex;
    flex-direction: column;
    align-items: center;
    width: 100%;
}

/* Mobile-first Header styling */
.main-header {
    text-align: center;
    width: 100%;
    max-width: 600px;
    margin-top: 10px;
    margin-bottom: 20px;
    padding: 1.5rem 1rem;
    background: var(--card-bg);
    border-radius: 20px;
    border: 1px solid var(--border-color);
    box-shadow: 0 4px 20px 0 rgba(0, 0, 0, 0.4);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}

.main-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 2rem !important;
    font-weight: 700;
    background: linear-gradient(90deg, #00e5ff, #8a2be2, #ff007f);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
    letter-spacing: 1px;
    line-height: 1.2;
}

.sub-title {
    font-size: 0.9rem;
    color: #94a3b8;
    font-weight: 300;
    line-height: 1.4;
}

/* Cards for responsive sizes */
.content-row {
    width: 100%;
    max-width: 1200px;
    margin: 0 auto;
}

.video-card, .output-card {
    background: var(--card-bg);
    border-radius: 24px;
    padding: 10px;
    border: 1px solid var(--border-color);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    height: fit-content;
}

.output-card {
    display: flex;
    flex-direction: column;
    gap: 15px;
}

.panel-title {
    font-family: 'Orbitron', sans-serif;
    color: var(--accent-color);
    font-size: 1.2rem;
    text-align: center;
    margin-bottom: 5px;
    letter-spacing: 1px;
}

.status-box textarea {
    font-family: 'Orbitron', sans-serif !important;
    font-weight: bold !important;
    text-align: center !important;
    color: #ff007f !important;
    font-size: 1.2rem !important;
}

.prob-matrix {
    border-radius: 12px !important;
    overflow: hidden !important;
}

/* Camera feeds must scale naturally to width */
.camera-feed {
    width: 100% !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    margin-bottom: 10px !important;
    /* Let height adjust automatically based on aspect ratio */
    height: auto !important;
}

.camera-feed img, .camera-feed video {
    border-radius: 12px !important;
    object-fit: cover !important;
    width: 100% !important;
    height: auto !important;
}

/* Animations */
@keyframes pulseGlow {
    0% { box-shadow: 0 0 10px rgba(0, 229, 255, 0.1); }
    50% { box-shadow: 0 0 20px rgba(0, 229, 255, 0.4); }
    100% { box-shadow: 0 0 10px rgba(0, 229, 255, 0.1); }
}

.video-container {
    border-radius: 16px;
    overflow: hidden;
    animation: pulseGlow 3s infinite ease-in-out;
}

.live-label {
    text-align: center;
    font-family: 'Orbitron', sans-serif;
    color: var(--accent-color);
    font-size: 1rem;
    margin-bottom: 15px;
    letter-spacing: 2px;
}

footer { display: none !important; }

/* Responsive Adjustments for Tablets/Desktops */
@media (min-width: 600px) {
    .gradio-container {
        padding: 30px !important;
    }
    .main-header {
        padding: 2rem;
        margin-top: 20px;
        margin-bottom: 30px;
        max-width: 800px;
    }
    .main-title {
        font-size: 3rem !important;
        letter-spacing: 2px;
    }
    .sub-title {
        font-size: 1.1rem;
    }
    .video-card, .output-card {
        padding: 1.5rem;
    }
}
"""

EMOTION_DATA = {
    "happy": {"color": (0, 215, 255), "message": "POSITIVE VIBES"},
    "sad": {"color": (255, 120, 0), "message": "EMOTIONAL DROP"},
    "angry": {"color": (0, 0, 255), "message": "ELEVATED STRESS"},
    "neutral": {"color": (200, 200, 200), "message": "SYSTEM NOMINAL"},
    "surprise": {"color": (255, 0, 255), "message": "HIGH ATTENTION"},
    "fear": {"color": (0, 100, 255), "message": "ANXIETY SIGNATURE"},
    "disgust": {"color": (50, 255, 50), "message": "AVERSION DETECTED"},
}


def draw_hud(frame, emotion, confidence):
    """Draws a scalable HUD on the frame."""
    height, width, _ = frame.shape

    # Scale thickness and fonts based on frame width (helps with mobile resolutions)
    scale_factor = width / 640.0

    data = EMOTION_DATA.get(emotion, EMOTION_DATA["neutral"])
    color = data["color"]
    message = data["message"]

    # UI Elements scaling
    thickness = max(2, int(6 * scale_factor))
    font_scale_main = max(0.5, 0.8 * scale_factor)
    font_scale_sub = max(0.3, 0.5 * scale_factor)
    rect_h = int(90 * scale_factor)

    # Bottom gradient overlay for readability
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, height - rect_h), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Borders
    cv2.rectangle(frame, (0, 0), (width, height), color, thickness)

    # Corner brackets
    length = int(40 * scale_factor)
    lines = [
        ((0, 0), (length, 0)),
        ((0, 0), (0, length)),  # TL
        ((width, 0), (width - length, 0)),
        ((width, 0), (width, length)),  # TR
        ((0, height), (length, height)),
        ((0, height), (0, height - length)),  # BL
        ((width, height), (width - length, height)),
        ((width, height), (width, height - length)),  # BR
    ]
    for start, end in lines:
        cv2.line(frame, start, end, color, int(thickness * 1.5))

    font = cv2.FONT_HERSHEY_DUPLEX

    # Emotion Label
    label = f"DOMINANT STATE: {emotion.upper()} | MATCH: {confidence:.1f}%"
    cv2.putText(
        frame,
        label,
        (int(20 * scale_factor), height - int(50 * scale_factor)),
        font,
        font_scale_sub,
        color,
        1,
    )

    # System Message
    cv2.putText(
        frame,
        message,
        (int(20 * scale_factor), height - int(20 * scale_factor)),
        font,
        font_scale_main,
        (255, 255, 255),
        max(1, int(2 * scale_factor)),
    )

    # Top Right Info
    cv2.putText(
        frame,
        "AFFECTIVE LOOP v2.1",
        (width - int(190 * scale_factor), int(30 * scale_factor)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale_sub,
        color,
        1,
    )
    cv2.putText(
        frame,
        "STATUS: ANALYZING",
        (width - int(190 * scale_factor), int(50 * scale_factor)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale_sub,
        (0, 255, 0),
        1,
    )

    return frame


last_emotion = "neutral"
last_confidence = 0.0
last_process_time = 0
last_emotion_dict = {
    "neutral": 1.0,
    "happy": 0.0,
    "sad": 0.0,
    "angry": 0.0,
    "fear": 0.0,
    "disgust": 0.0,
    "surprise": 0.0,
}
last_message = "SYSTEM NOMINAL"


def process_frame(input_image):
    global last_emotion, last_confidence, last_process_time, last_emotion_dict, last_message

    if input_image is None:
        return None, last_emotion_dict, last_message

    frame = cv2.cvtColor(input_image, cv2.COLOR_RGB2BGR)
    current_time = time.time()

    # Throttle AI inference to once every 1.5 seconds to prevent CPU overload on cloud servers
    if current_time - last_process_time > 1.5:
        try:
            # Downscale frame specifically for the DeepFace engine to exponentially speed up processing
            small_frame = cv2.resize(frame, (320, 240))
            analysis = DeepFace.analyze(
                img_path=small_frame,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="opencv",
                silent=True,
            )

            if analysis and isinstance(analysis, list):
                result = analysis[0]
                last_emotion = result["dominant_emotion"]
                last_confidence = result["emotion"][last_emotion]

                # Update telemetry metrics
                last_emotion_dict = {k: v / 100.0 for k, v in result["emotion"].items()}
                last_message = EMOTION_DATA.get(last_emotion, EMOTION_DATA["neutral"])[
                    "message"
                ]

            last_process_time = current_time
        except Exception as e:
            print(f"DeepFace Error: {e}")
            last_process_time = current_time

    frame = draw_hud(frame, last_emotion, last_confidence)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), last_emotion_dict, last_message


def build_ui():
    theme = gr.themes.Soft(
        primary_hue="cyan",
        secondary_hue="indigo",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui"],
    )

    with gr.Blocks(theme=theme, css=custom_css, title="Sentient Interface") as demo:
        with gr.Column(elem_classes="main-wrapper"):
            with gr.Column(elem_classes="main-header"):
                gr.Markdown("<h1 class='main-title'>SENTIENT ENGAGE</h1>")
                gr.Markdown(
                    "<p class='sub-title'>Real-time Affective Computing Engine<br>Emotion & Cognitive State Analysis</p>"
                )

            with gr.Row(elem_classes="content-row"):
                with gr.Column(elem_classes="video-card", scale=2):
                    with gr.Group(elem_classes="video-container"):
                        gr.Markdown(
                            "<div class='live-label'>&bull; LIVE UPLINK &bull;</div>"
                        )
                        # No fixed height, relies on CSS for dynamic scaling. Mobile first widths.
                        image_in = gr.Image(
                            sources=["webcam"],
                            streaming=True,
                            show_label=False,
                            elem_classes="camera-feed",
                        )
                        image_out = gr.Image(
                            show_label=False,
                            interactive=False,
                            elem_classes="camera-feed",
                        )

                with gr.Column(elem_classes="output-card", scale=1):
                    gr.Markdown("<h3 class='panel-title'>DIAGNOSTIC TELEMETRY</h3>")
                    text_out = gr.Textbox(
                        label="SYSTEM STATUS",
                        value="SYSTEM NOMINAL",
                        interactive=False,
                        elem_classes="status-box",
                    )
                    label_out = gr.Label(
                        num_top_classes=7,
                        label="AFFECTIVE PROBABILITIES",
                        value={"neutral": 1.0},
                        elem_classes="prob-matrix",
                    )

                # Connect streaming
                image_in.stream(
                    fn=process_frame,
                    inputs=[image_in],
                    outputs=[image_out, label_out, text_out],
                    concurrency_limit=2,
                )

    return demo


if __name__ == "__main__":
    app = build_ui()
    # Bind to 0.0.0.0 to allow external connections on Render
    app.launch(server_name="0.0.0.0", server_port=7860)

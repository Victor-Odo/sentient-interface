import cv2
import threading
import time
from deepface import DeepFace


# --- Configuration & Shared State ---
class EmotionState:
    def __init__(self):
        self.current_frame = None
        self.processing = False
        self.current_emotion = "neutral"
        self.confidence = 0.0
        self.stopped = False
        self.lock = threading.Lock()

    def update_frame(self, frame):
        with self.lock:
            self.current_frame = frame.copy()

    def get_frame(self):
        with self.lock:
            return self.current_frame


# --- Thread B: The Inference Engine ---
def emotion_inference_worker(state):
    """
    Runs in a separate thread (Thread B).
    Analyzes the latest frame for emotion ~once per second.
    This prevents the DeepFace model from blocking the UI.
    """
    print("[System] Inference thread started...")

    # Pre-load the model to avoid first-frame lag
    try:
        DeepFace.build_model("Emotion")
        print("[System] DeepFace model loaded.")
    except Exception as e:
        print(f"[Warning] Model pre-load skipped: {e}")

    while not state.stopped:
        frame = state.get_frame()

        if frame is None:
            time.sleep(0.1)
            continue

        # Check if we are already processing an image
        if not state.processing:
            state.processing = True

            try:
                # Analyze the frame
                analysis = DeepFace.analyze(
                    img_path=frame,
                    actions=["emotion"],
                    enforce_detection=False,
                    detector_backend="opencv",
                    silent=True,
                )

                if analysis and isinstance(analysis, list):
                    result = analysis[0]
                    dominant_emotion = result["dominant_emotion"]
                    emotion_score = result["emotion"][dominant_emotion]

                    state.current_emotion = dominant_emotion
                    state.confidence = emotion_score
                else:
                    state.current_emotion = "neutral"
                    state.confidence = 0.0

            except Exception as e:
                pass

            finally:
                state.processing = False

        # Throttling: Sleep 1.5s to aggressively save local CPU load and match Web behavior
        time.sleep(1.5)


# --- UI Helper Functions ---
EMOTION_DATA = {
    "happy": {
        "color": (0, 215, 255),
        "message": "POSITIVE VIBES DETECTED",
        "icon": "😊",
    },
    "sad": {"color": (255, 120, 0), "message": "EMOTIONAL DROP DETECTED", "icon": "😔"},
    "angry": {"color": (0, 0, 255), "message": "ELEVATED STRESS METRICS", "icon": "😠"},
    "neutral": {"color": (200, 200, 200), "message": "SYSTEM NOMINAL", "icon": "😐"},
    "surprise": {
        "color": (255, 0, 255),
        "message": "HIGH ATTENTION ENGAGED",
        "icon": "😲",
    },
    "fear": {"color": (0, 100, 255), "message": "ANXIETY SIGNATURES", "icon": "😨"},
    "disgust": {"color": (50, 255, 50), "message": "AVERSION DETECTED", "icon": "🤢"},
}


def draw_hud(frame, emotion, confidence, fps_text="FPS: --"):
    """Draws a sci-fi inspired HUD directly on the frame."""
    height, width, _ = frame.shape

    data = EMOTION_DATA.get(emotion, EMOTION_DATA["neutral"])
    color = data["color"]  # BGR
    message = data["message"]

    # 1. Overlay dark gradient at bottom for text readability
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, height - 120), (width, height), (0, 0, 0), -1)
    # Blend with original
    alpha = 0.7
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # 2. Draw cinematic borders
    thickness = 8
    cv2.rectangle(frame, (0, 0), (width, height), color, thickness)

    # Corner brackets for HUD feel
    length = 50
    t = 4
    # Top Left
    cv2.line(frame, (0, 0), (length, 0), color, thickness * 2)
    cv2.line(frame, (0, 0), (0, length), color, thickness * 2)
    # Top Right
    cv2.line(frame, (width, 0), (width - length, 0), color, thickness * 2)
    cv2.line(frame, (width, 0), (width, length), color, thickness * 2)
    # Bottom Left
    cv2.line(frame, (0, height), (length, height), color, thickness * 2)
    cv2.line(frame, (0, height), (0, height - length), color, thickness * 2)
    # Bottom Right
    cv2.line(frame, (width, height), (width - length, height), color, thickness * 2)
    cv2.line(frame, (width, height), (width, height - length), color, thickness * 2)

    # 3. Text rendering
    font = cv2.FONT_HERSHEY_DUPLEX

    # Emotion Label
    label = f"DOMINANT STATE: {emotion.upper()} | MATCH: {confidence:.1f}%"
    cv2.putText(frame, label, (30, height - 70), font, 0.7, color, 1)

    # System Message
    cv2.putText(frame, message, (30, height - 30), font, 1.0, (255, 255, 255), 2)

    # Top Right Info (FPS + Scanning)
    cv2.putText(
        frame,
        "AFFECTIVE LOOP v2.0",
        (width - 250, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
    )
    cv2.putText(
        frame,
        f"STATUS: ANALYZING",
        (width - 250, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
    )

    return frame


# --- Thread A: Main UI Loop ---
def main():
    # 1. Setup Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

    # 2. Setup Shared State and Worker Thread
    shared_state = EmotionState()

    worker = threading.Thread(
        target=emotion_inference_worker, args=(shared_state,), daemon=True
    )
    worker.start()

    print("[System] Main UI loop started. Press 'q' to quit.")

    # 3. Main Loop
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        shared_state.update_frame(frame)

        current_emotion = shared_state.current_emotion
        confidence = shared_state.confidence

        # Draw the new HUD
        frame = draw_hud(frame, current_emotion, confidence)

        cv2.imshow("Affective Interface System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            shared_state.stopped = True
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("[System] Application closed.")


if __name__ == "__main__":
    main()

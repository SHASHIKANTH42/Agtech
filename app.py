"""
Agri Rover - Intelligent Plant Disease Detection and Treatment System
Enhanced with:
 - Accurate 'No Plant Detected' filter using green-color detection
 - Red/Green bounding boxes on live camera stream
 - Real-time automatic disease detection and cure suggestions
 - Pump control automation via GPIO
 - Flask dashboard with live updates
"""

import os

import time
import threading
from datetime import datetime, timedelta
from flask import Flask, render_template, Response, request, jsonify
import cv2
import numpy as np
import tensorflow as tf
import requests

# ---------------- CONFIG ----------------
MODEL_PATH = r"C:\Users\Pasul\OneDrive\Documents\Desktop\rover\PlantDetectionModel.h5"
MODEL_INPUT_SIZE = (128, 128)

CURE_API_URL = ""  # optional external API for treatment info

DETECTION_INTERVAL = 5.0
DETECTION_CONF_THRESHOLD = 0.75
PUMP_ON_DURATION = 8.0
MIN_TIME_BETWEEN_ACTIONS = 120

# GPIO pins
IN1, IN2, IN3, IN4 = 17, 18, 22, 23
PUMP_PIN = 24
SOIL_PIN = 25

HOST = "0.0.0.0"
PORT = 5000

CURE_GUIDE = {
    "Tomato___Bacterial_spot": "Spray copper-based bactericide. Remove infected leaves and avoid overhead irrigation.",
    "Tomato___Early_blight": "Apply fungicide (e.g., chlorothalonil) and remove heavily infected leaves. Rotate crops.",
    "Tomato___Late_blight": "Use mancozeb or copper oxychloride. Immediately remove infected plants and avoid wetting foliage.",
    "Tomato___Leaf_Mold": "Improve air circulation and apply appropriate fungicide. Reduce humidity around plants.",
    "Tomato___Septoria_leaf_spot": "Remove infected foliage and apply fungicide on schedule.",
    "Tomato___Spider_mites": "Use miticides or insecticidal soap; encourage predatory mites and reduce dust.",
    "Tomato___Target_Spot": "Prune infected leaves and apply recommended fungicides.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Control whiteflies (vector) and remove infected plants; no cure for virus.",
    "Tomato___Tomato_mosaic_virus": "Sanitize tools and remove infected plants; resistant varieties recommended.",
    "Tomato___healthy": "Healthy — no action needed."
}

CLASS_NAMES = [
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]
# ----------------------------------------

# ---------- FLASK ----------
app = Flask(__name__, template_folder="templates")

# ---------- GPIO ----------
try:
    import RPi.GPIO as GPIO
    GPIO.setwarnings(False)
    IS_RPI = True
except Exception:
    IS_RPI = False
    class FakeGPIO:
        BCM = "BCM"; OUT = "OUT"; IN = "IN"; HIGH = 1; LOW = 0
        def setwarnings(self, v): pass
        def setmode(self, m): print("[SIM] GPIO mode", m)
        def setup(self, p, m): print(f"[SIM] setup {p} {m}")
        def output(self, p, v): print(f"[SIM] output {p}->{v}")
        def input(self, p): return 1
        def cleanup(self): print("[SIM] cleanup")
    GPIO = FakeGPIO()

GPIO.setmode(GPIO.BCM)
for pin in (IN1, IN2, IN3, IN4):
    GPIO.setup(pin, GPIO.OUT)
    GPIO.output(pin, GPIO.LOW)
GPIO.setup(PUMP_PIN, GPIO.OUT)
GPIO.output(PUMP_PIN, GPIO.LOW)
GPIO.setup(SOIL_PIN, GPIO.IN)

# ---------- LOAD MODEL ----------
print("[INFO] Loading model from:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)
print("[INFO] Model loaded.")

# ---------- CAMERA ----------
USE_PICAMERA2 = False
try:
    from picamera2 import Picamera2
    USE_PICAMERA2 = True
    print("[INFO] Using Pi Camera.")
except Exception:
    print("[INFO] Using OpenCV camera.")

_cam = None
_cam_lock = threading.Lock()

def camera_init(camera_index=0):
    global _cam
    with _cam_lock:
        if USE_PICAMERA2:
            picam2 = Picamera2()
            config = picam2.create_preview_configuration(main={"size": (640, 480)})
            picam2.configure(config)
            picam2.start()
            _cam = picam2
        else:
            cap = cv2.VideoCapture(camera_index)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            _cam = cap

def camera_read():
    with _cam_lock:
        if _cam is None:
            return None
        if USE_PICAMERA2:
            return _cam.capture_array()
        else:
            ret, frame = _cam.read()
            return frame if ret else None

# ---------- PLANT DETECTION (Green Mask) ----------
def has_leaf(frame, green_thresh=5000):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    green_pixels = cv2.countNonZero(mask)
    return green_pixels > green_thresh

# ---------- CONTROL ----------
def motors_stop():
    for p in (IN1, IN2, IN3, IN4): GPIO.output(p, GPIO.LOW)
def move_forward():
    GPIO.output(IN1, GPIO.HIGH); GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.HIGH); GPIO.output(IN4, GPIO.LOW)
def move_backward():
    GPIO.output(IN1, GPIO.LOW); GPIO.output(IN2, GPIO.HIGH)
    GPIO.output(IN3, GPIO.LOW); GPIO.output(IN4, GPIO.HIGH)
def turn_left():
    GPIO.output(IN1, GPIO.LOW); GPIO.output(IN2, GPIO.HIGH)
    GPIO.output(IN3, GPIO.HIGH); GPIO.output(IN4, GPIO.LOW)
def turn_right():
    GPIO.output(IN1, GPIO.HIGH); GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.LOW); GPIO.output(IN4, GPIO.HIGH)

def check_soil(): return bool(GPIO.input(SOIL_PIN))
def pump_on(): GPIO.output(PUMP_PIN, GPIO.HIGH)
def pump_off(): GPIO.output(PUMP_PIN, GPIO.LOW)

# ---------- MODEL PREDICTION ----------
def preprocess_frame_for_model(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, MODEL_INPUT_SIZE)
    x = img.astype("float32") / 255.0
    return np.expand_dims(x, axis=0)

def predict_from_frame(frame):
    x = preprocess_frame_for_model(frame)
    preds = model.predict(x, verbose=0)
    idx = int(np.argmax(preds[0]))
    label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else "Unknown"
    confidence = float(np.max(preds[0]))
    return label, confidence

def fetch_cure_for(disease_name):
    if not disease_name or disease_name.lower().endswith("healthy"):
        return "No treatment needed."
    if CURE_API_URL:
        try:
            r = requests.get(CURE_API_URL + requests.utils.quote(disease_name, safe=''), timeout=6)
            if r.status_code == 200:
                data = r.json()
                for key in ("cure", "treatment", "recommendation"):
                    if key in data: return data[key]
        except Exception as e:
            app.logger.debug("API fetch failed: %s", e)
    return CURE_GUIDE.get(disease_name, "No cure info available. Consult agronomist.")

# ---------- SHARED STATE ----------
latest_detection = {"label": None, "confidence": 0.0, "cure": None, "timestamp": None, "action_taken_until": None, "last_action_time": None}
state_lock = threading.Lock()

# ---------- DETECTION LOOP ----------
def auto_detection_loop():
    app.logger.info("Auto-detection thread running...")
    while True:
        try:
            frame = camera_read()
            if frame is None:
                time.sleep(0.5); continue

            # No plant detected
            if not has_leaf(frame):
                with state_lock:
                    latest_detection.update({
                        "label": "No Plant Detected",
                        "confidence": 0.0,
                        "cure": "No plant found in frame.",
                        "timestamp": datetime.utcnow().isoformat()
                    })
                time.sleep(DETECTION_INTERVAL)
                continue

            label, conf = predict_from_frame(frame)
            now = datetime.utcnow()

            with state_lock:
                latest_detection.update({
                    "label": label,
                    "confidence": conf,
                    "timestamp": now.isoformat(),
                    "cure": fetch_cure_for(label)
                })

            # disease trigger
            is_disease = ("healthy" not in label.lower()) and ("no plant" not in label.lower())
            if is_disease and conf >= DETECTION_CONF_THRESHOLD:
                last = latest_detection.get("last_action_time")
                allow_action = (not last) or (now - datetime.fromisoformat(last) > timedelta(seconds=MIN_TIME_BETWEEN_ACTIONS))
                if allow_action:
                    app.logger.info(f"[AUTO] Disease '{label}' ({conf:.2f}) - Activating pump")
                    pump_on()
                    with state_lock:
                        latest_detection["last_action_time"] = now.isoformat()
                    time.sleep(PUMP_ON_DURATION)
                    pump_off()
                    app.logger.info("[AUTO] Pump off after treatment")
            time.sleep(DETECTION_INTERVAL)
        except Exception as ex:
            app.logger.exception("Detection loop error: %s", ex)
            time.sleep(2)

# ---------- CAMERA STREAM WITH BOX ----------
def mjpeg_stream_generator():
    while True:
        frame = camera_read()
        if frame is None:
            time.sleep(0.1)
            continue

        if not has_leaf(frame):
            color = (0, 0, 255)
            text = "No Plant Detected"
        else:
            with state_lock:
                label = latest_detection.get("label", "")
                conf = latest_detection.get("confidence", 0)
            if "healthy" in str(label).lower():
                color = (0, 255, 0)
                text = f"Healthy ({conf*100:.1f}%)"
            elif "no plant" in str(label).lower():
                color = (0, 0, 255)
                text = "No Plant Detected"
            else:
                color = (0, 0, 255)
                text = f"{label} ({conf*100:.1f}%)"

        h, w, _ = frame.shape
        cv2.rectangle(frame, (30, 30), (w-30, h-30), color, 3)
        cv2.putText(frame, text, (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

        ret, jpg = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg.tobytes() + b'\r\n')

# ---------- ROUTES ----------
@app.route("/")
def index(): return render_template("index.html")

@app.route("/camera_feed")
def camera_feed(): return Response(mjpeg_stream_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/move", methods=["POST"])
def route_move():
    action = (request.get_json() or {}).get("action", "")
    try:
        {"forward": move_forward, "backward": move_backward, "left": turn_left, "right": turn_right, "stop": motors_stop}.get(action, motors_stop)()
        return jsonify({"status": "ok", "action": action})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

@app.route("/toggle_pump", methods=["POST"])
def route_toggle_pump():
    cmd = (request.get_json() or {}).get("cmd", "")
    pump_on() if cmd == "on" else pump_off()
    return jsonify({"status": "ok", "cmd": cmd})

@app.route("/soil_status")
def route_soil_status():
    return jsonify({"soil_dry": check_soil()})

@app.route("/latest_detection")
def route_latest_detection():
    with state_lock:
        return jsonify(dict(latest_detection))

# ---------- START ----------
def start_background_thread():
    t = threading.Thread(target=auto_detection_loop, daemon=True)
    t.start()
    return t

if __name__ == "__main__":
    try:
        camera_init(0)
        start_background_thread()
        app.run(host=HOST, port=PORT, debug=False, threaded=True)
    except KeyboardInterrupt:
        print("\n[INFO] Exit requested.")
    finally:
        GPIO.cleanup()
        if _cam and not USE_PICAMERA2:
            _cam.release()

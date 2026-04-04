import os
import time
import subprocess
import threading
import queue
import numpy as np
import pytesseract
import cv2
from ultralytics import YOLO
from picamera2 import Picamera2
import RPi.GPIO as GPIO
import bluetooth

# ── Audio environment ──────────────────────────────────────────────
os.environ["AUDIODEV"]        = "hw:0,0"
os.environ["SDL_AUDIODRIVER"] = "alsa"
os.environ["DISPLAY"]         = ""

  SETTINGS — edit only here
RAME_WIDTH     = 640
FRAME_HEIGHT    = 480
CONF_THRESHOLD  = 0.35
DETECTION_DELAY = 3.5        # seconds between close-object alerts
FAR_DELAY       = 7.0        # seconds between far-object alerts
OCR_DELAY       = 8.0        # seconds between OCR reads
MODEL_PATH      = "/home/kawther/yolov8n-oiv7_openvino_model"

PANIC_PIN       = 17         # GPIO BCM pin number
PANIC_COOLDOWN  = 30         # seconds before panic can fire again

  DISTANCE THRESHOLDS  (bounding-box area in pixels)
#  Larger number = object must be bigger (closer) to trigger alert
ISTANCE_THRESHOLDS = {
    "person": 5000,       "boy": 5000,        "girl": 5000,
    "man": 5000,          "woman": 5000,       "human body": 5000,
    "car": 12000,         "truck": 18000,      "bus": 18000,
    "motorcycle": 6000,   "bicycle": 5000,
    "train": 20000,       "taxi": 12000,       "van": 15000,
    "traffic light": 3000,"stop sign": 3000,
    "traffic sign": 3000, "parking meter": 2000,
    "chair": 4000,        "table": 6000,       "door": 5000,
    "stairs": 5000,       "couch": 6000,       "ladder": 4000,
    "window": 4000,       "wheelchair": 5000,
    "cat": 3000,          "dog": 3000,         "horse": 8000,
    "bear": 8000,         "elephant": 12000,
}

  SPEECH — two priority queues
#  _urgent_queue → close objects + panic  (spoken first always)
#  _normal_queue → far objects + OCR      (spoken when urgent empty)
urgent_queue = queue.Queue(maxsize=3)
_normal_queue = queue.Queue(maxsize=5)

def _speech_worker():
    """Single worker thread — drains urgent before normal."""
    while True:
        text   = None
        source = None

        # Always check urgent first
        try:
            text   = _urgent_queue.get_nowait()
            source = _urgent_queue
        except queue.Empty:
            try:
                text   = _normal_queue.get_nowait()
                source = _normal_queue
            except queue.Empty:
                time.sleep(0.05)
                continue

        if text is None:
            break   # shutdown signal

        try:
            proc = subprocess.Popen(
                ["espeak", "-s", "150", "-a", "200", "--stdout", text],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL
            )
            audio_data, _ = proc.communicate()
            if audio_data:
                aplay = subprocess.Popen(
                    ["aplay", "-q", "-"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                aplay.communicate(input=audio_data)
        except Exception as e:
            print(f"[SPEECH] Error: {e}")
        finally:
            source.task_done()

threading.Thread(
    target=_speech_worker, daemon=True, name="speech_worker"
).start()

def speak(text: str, urgent: bool = False):
    """
    urgent=True  → close objects and panic alerts (high priority)
    urgent=False → far objects and OCR (low priority)
    Drops silently if the target queue is full.
    """
    if not text:
        return
    target = _urgent_queue if urgent else _normal_queue
    try:
        target.put_nowait(text)
    except queue.Full:
        pass

  #OCR
_last_ocr_said = ""

def get_text(frame):
    """Extract readable text from frame. Returns None if nothing new found."""
    global _last_ocr_said
    gray       = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    brightness = np.mean(gray)

    # Skip too dark or too bright frames
    if brightness < 50 or brightness > 210:
        return None

    resized = cv2.resize(gray, None, fx=2.0, fy=2.0,
                         interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(resized, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    try:
        data = pytesseract.image_to_data(
            binary,
            config="--oem 3 --psm 6 -l eng",
            output_type=pytesseract.Output.DICT
        )
    except Exception:
        return None

    words = []
    for i in range(len(data["text"])):
        conf = int(data["conf"][i])
        word = str(data["text"][i]).strip()
        if conf < 85 or len(word) < 3:
            continue
        if sum(c.isalpha() for c in word) < 3:
            continue
        if not word.isascii():
            continue
        words.append(word)

    if not words:
        return None

    text = " ".join(words[:4])
    if text == _last_ocr_said:
        return None     # don't repeat the same sign
    _last_ocr_said = text
    return text

#  BLUETOOTH — Pi is SERVER, phone is CLIENT

_bt_client_sock = None   # the connected phone socket
_bt_lock        = threading.Lock()
_bt_server_sock = None   # the listening server socket

def _bt_server_loop():
    """
    Runs forever in background.
    Accepts phone connection, monitors it, cleans up on disconnect.
    """
    global _bt_client_sock, _bt_server_sock

    # Create and bind the server socket once
    try:
        server_sock = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
        server_sock.bind(("", bluetooth.PORT_ANY))
        server_sock.listen(1)
        port = server_sock.getsockname()[1]
        _bt_server_sock = server_sock

        # Advertise so phone can find Pi by name
        bluetooth.advertise_service(
            server_sock,
            "VisionAssistant",
            service_classes=[bluetooth.SERIAL_PORT_CLASS],
            profiles=[bluetooth.SERIAL_PORT_PROFILE]
        )
        print(f"[BT] ✅ Server ready on RFCOMM port {port} — waiting for phone...")
        speak("Bluetooth ready. Waiting for phone connection.", urgent=False)

    except Exception as e:
        print(f"[BT] ❌ Failed to start server: {e}")
        speak("Bluetooth server failed to start.", urgent=True)
        return

    # Accept connections loop
    while True:
        client_sock = None
        try:
            print("[BT] Waiting for phone to connect...")
            client_sock, client_info = server_sock.accept()
            print(f"[BT] ✅ Phone connected from {client_info}")
            speak("Phone connected.", urgent=True)

            with _bt_lock:
                _bt_client_sock = client_sock

            # Monitor — block here until phone disconnects
            while True:
                try:
                    data = client_sock.recv(1)
                    if not data:
                        break   # clean disconnect
                except Exception:
                    break       # error or forced disconnect

            print("[BT] Phone disconnected.")
            speak("Phone disconnected. Waiting to reconnect.", urgent=False)

        except Exception as e:
            print(f"[BT] Connection error: {e}")

        finally:
            with _bt_lock:
                _bt_client_sock = None
            if client_sock:
                try:
                    client_sock.close()
                except Exception:
                    pass

        # Small pause before accepting next connection
        time.sleep(1)

def _bt_send(message: str):
    """Send a message to the connected phone. Used for PANIC."""
    with _bt_lock:
        sock = _bt_client_sock
    if sock is None:
        print("[BT] ❌ Phone not connected — cannot send PANIC")
        speak("Warning. Phone not connected. Panic alert not sent.", urgent=True)
        return
    try:
        sock.send(message)
        print(f"[BT] ✅ Sent to phone: {message}")
    except Exception as e:
        print(f"[BT] ❌ Send failed: {e}")
        with _bt_lock:
            _bt_client_sock = None

#  PANIC BUTTON
_last_panic_time = 0

def send_panic():
    global _last_panic_time
    now = time.time()
    if now - _last_panic_time < PANIC_COOLDOWN:
        remaining = int(PANIC_COOLDOWN - (now - _last_panic_time))
        print(f"[PANIC] Cooldown active — {remaining}s remaining")
        return
    _last_panic_time = now
    print("[PANIC] ⚡ PANIC triggered!")
    speak("Emergency alert sent. Help is on the way.", urgent=True)
    threading.Thread(
        target=_bt_send,
        args=("PANIC",),
        daemon=True,
        name="panic_send"
    ).start()

def _panic_gpio_callback(channel):
    print("[PANIC] ⚡ Button pressed!")
    send_panic()
#  GPIO SETUP
GPIO.setmode(GPIO.BCM)
GPIO.setup(PANIC_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.add_event_detect(
    PANIC_PIN,
    GPIO.FALLING,
    callback=_panic_gpio_callback,
    bouncetime=2000
)
print(f"✅ Panic button ready — GPIO {PANIC_PIN} (BCM) → Button → GND")

#  LOAD MODEL
print("Loading YOLO model...")
model = YOLO(MODEL_PATH, task="detect")
print(f"✅ Model loaded — {len(model.names)} classes")

#  CAMERA
print("Starting camera...")
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(
    main={"format": "RGB888", "size": (FRAME_WIDTH, FRAME_HEIGHT)},
    controls={"FrameRate": 30, "AeEnable": True, "AwbEnable": True}
))
picam2.start()
time.sleep(2)
print("✅ Camera ready!\n")

# ── Start Bluetooth server in background ───────────────────
threading.Thread(
    target=_bt_server_loop, daemon=True, name="bt_server"
).start()

speak("System ready.", urgent=True)

#  MAIN LOOP
last_close_time = 0    # last time a close-object alert was spoken
last_far_time   = 0    # last time a far-object alert was spoken
last_ocr_time   = 0    # last time OCR was spoken
last_close_msg  = ""   # last close alert text (to avoid repeating)
last_far_msg    = ""   # last far alert text
frame_count     = 0
results         = None

try:
    while True:
        frame        = picam2.capture_array()
        frame_count += 1
        now          = time.time()

        # ── Run YOLO every 3rd frame (saves CPU on Pi 4) ──
        if frame_count % 3 != 0:
            continue

        results = model.predict(
            source=frame,
            imgsz=320,
            device="cpu",
            conf=CONF_THRESHOLD,
            verbose=False
        )

        close_alerts = []   # objects that are dangerously close
        far_alerts   = []   # objects detected but far away
        seen_keys    = set()

        for box in results[0].boxes:
            cls_id          = int(box.cls[0])
            label           = model.names[cls_id]
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            x_center        = (x1 + x2) / 2
            area            = (x2 - x1) * (y2 - y1)

            # Determine direction
            if x_center < FRAME_WIDTH * 0.33:
                direction = "on your left"
            elif x_center > FRAME_WIDTH * 0.66:
                direction = "on your right"
            else:
                direction = "straight ahead"

            threshold = DISTANCE_THRESHOLDS.get(label.lower(), 5000)
            is_close  = area > threshold
            key       = f"{label}_{direction}"

            if key in seen_keys:
                continue    # skip duplicates
            seen_keys.add(key)

            if is_close:
                close_alerts.append(f"{label} {direction}")
                print(f"[CLOSE] {label} | {direction} | area={int(area)}")
            else:
                far_alerts.append(f"{label} {direction}")
                print(f"[FAR]   {label} | {direction} | area={int(area)}")

        # ── Speak close objects (urgent — always first) ───
        if close_alerts and (now - last_close_time > DETECTION_DELAY):
            msg = " and ".join(close_alerts[:2])
            if msg != last_close_msg or (now - last_close_time > DETECTION_DELAY * 2):
                speak(msg, urgent=True)
                print(f"[ALERT-CLOSE] {msg}")
                last_close_msg  = msg
                last_close_time = now

        # ── Speak far objects (normal — only when urgent empty) ──
        if far_alerts and (now - last_far_time > FAR_DELAY):
            # Only speak far objects if no close danger right now
            if not close_alerts:
                msg = " and ".join(far_alerts[:2])
                if msg != last_far_msg:
                    speak(msg, urgent=False)
                    print(f"[ALERT-FAR] {msg}")
                    last_far_msg  = msg
                    last_far_time = now

        # ── OCR every 20 processed frames ─────────────────
        if frame_count % 60 == 0 and (now - last_ocr_time > OCR_DELAY):
            # Only run OCR when scene is clear of close objects
            if not close_alerts:
                ocr_text = get_text(frame)
                if ocr_text:
                    speak(f"Sign reads {ocr_text}", urgent=False)
                    print(f"[OCR] {ocr_text}")
                    last_ocr_time = now

        # ── Status log every 60 processed frames ──────────
        if frame_count % 180 == 0:
            with _bt_lock:
                bt_connected = _bt_client_sock is not None
            bt_status = "Phone connected ✅" if bt_connected else "Waiting for phone ⏳"
            print(
                f"[INFO] frame={frame_count} | "
                f"objects={len(results[0].boxes)} | "
                f"urgent_q={_urgent_queue.qsize()} | "
                f"normal_q={_normal_queue.qsize()} | "
                f"BT={bt_status}"
            )

except KeyboardInterrupt:
    print("\n[INFO] Stopped by user.")

finally:
    print("[INFO] Shutting down...")

    # Stop speech worker
    try:
        _urgent_queue.put_nowait(None)
    except queue.Full:
        pass

    # Stop camera
    try:
        picam2.close()
    except Exception:
        pass

    # Clean GPIO
    try:
        GPIO.cleanup()
    except Exception:
        pass

    # Close Bluetooth
    with _bt_lock:
        if _bt_client_sock:
            try:
                _bt_client_sock.close()
            except Exception:
                pass
        _bt_client_sock = None

    if _bt_server_sock:
        try:
            _bt_server_sock.close()
        except Exception:
            pass

    print("[INFO] Shutdown complete.")
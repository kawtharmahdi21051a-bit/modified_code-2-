import cv2
import time
from ultralytics import YOLO
from collections import Counter
import pytesseract
import re
import numpy as np
import os
import platform

# Install: pip install gtts pygame
try:
    from gtts import gTTS
    import pygame
    pygame.mixer.init()
    TTS_METHOD = "gtts"
except ImportError:
    print("⚠ gTTS/pygame not installed. Install with: pip install gtts pygame")
    print("  Falling back to system TTS")
    TTS_METHOD = "system"

# Path to Tesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# -------------------------
# CONFIGURATION
# -------------------------
MODEL_NAME = "yolov8s.pt"
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CONFIDENCE_THRESHOLD = 0.45
DETECTION_INTERVAL = 2.5
ALTERNATE_OCR = True
DEBUG_MODE = False  # Set to True for debugging

# -------------------------
# RELIABLE TTS OPTIONS
# -------------------------
def speak_gtts(text):
    """Google TTS - High quality, always works"""
    try:
        print(f"🔊 Speaking: {text}")
        # Create unique filename to avoid conflicts
        temp_file = f"temp_speech_{int(time.time() * 1000)}.mp3"
        
        # Create speech file
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(temp_file)
        
        # Play using pygame (much more reliable than playsound)
        pygame.mixer.music.load(temp_file)
        pygame.mixer.music.play()
        
        # Wait for playback to finish
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
        
        # Clean up
        pygame.mixer.music.unload()
        time.sleep(0.1)  # Small delay to ensure file is released
        
        try:
            os.remove(temp_file)
        except:
            pass  # If file is still locked, ignore
            
    except Exception as e:
        print(f"⚠ gTTS Error: {e}")

def speak_system(text):
    """System TTS - Fallback option"""
    import subprocess
    print(f"🔊 Speaking: {text}")
    
    system = platform.system()
    try:
        if system == "Windows":
            # Windows SAPI
            import win32com.client
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            speaker.Speak(text)
        elif system == "Linux":
            subprocess.run(['espeak', text], check=False)
        elif system == "Darwin":
            subprocess.run(['say', text], check=False)
    except Exception as e:
        print(f"⚠ System TTS Error: {e}")

def speak(text):
    """Main TTS function - uses best available method"""
    if TTS_METHOD == "gtts":
        speak_gtts(text)
    else:
        speak_system(text)

# -------------------------
# Setup YOLO
# -------------------------
print(f"Loading YOLO model: {MODEL_NAME}")
try:
    model = YOLO(MODEL_NAME.replace('.pt', '.onnx'))
    print("✓ Using ONNX model")
except:
    model = YOLO(MODEL_NAME)
    print("⚠ Using PyTorch model")

model.to('cpu')

# -------------------------
# Camera Setup
# -------------------------
cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

# -------------------------
# Helper Functions
# -------------------------
def clean_text(text):
    """Clean OCR text"""
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = ' '.join(text.split())
    if len(text) >= 4 and any(c.isalpha() for c in text):
        return text
    return ""

def fast_ocr(frame):
    """Fast OCR"""
    h, w = frame.shape[:2]
    roi = frame[h//4:3*h//4, w//4:3*w//4]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text = pytesseract.image_to_string(binary, config='--psm 6 --oem 1').strip()
    cleaned = clean_text(text)
    
    if len(cleaned) >= 4 and any(c.isalpha() for c in cleaned):
        return cleaned
    return ""

# -------------------------
#
#Main Loop
# -------------------------
last_said = ""
last_detection_time = time.time()
detection_cycle = 0
text_detection_count = 0

print("\n" + "="*50)
print("DETECTION ACTIVE")
print(f"TTS Method: {TTS_METHOD}")
print(f"Debug mode: {DEBUG_MODE}")
print("="*50)
print("Press 'q' to quit\n")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Cannot read frame")
            break

        cv2.imshow('Detection', frame)

        current_time = time.time()
        
        if current_time - last_detection_time >= DETECTION_INTERVAL:
            detection_start = time.time()
            detected = []
            
            detection_cycle += 1
            run_ocr = (detection_cycle % 2 == 0) if ALTERNATE_OCR else True

            # --- YOLO Detection ---
            results = model.predict(
                frame,
                verbose=False,
                conf=CONFIDENCE_THRESHOLD,
                iou=0.45,
                max_det=30,
                device='cpu'
            )
            
            names = results[0].names
            seen_objects = set()
            
            for box in results[0].boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = names[cls]
                
                if label not in seen_objects:
                    detected.append(label)
                    seen_objects.add(label)

            # --- OCR Detection ---
            text_detected = ""
            has_text = False
            if run_ocr:
                text_detected = fast_ocr(frame)
                if text_detected and len(text_detected) > 3:
                    detected.append("text")
                    has_text = True
                    text_detection_count += 1
                else:
                    if text_detection_count > 0:
                        text_detection_count -= 1
            
            # Reset if text disappeared
            if not has_text and "text" in last_said:
                if text_detection_count == 0:
                    if DEBUG_MODE:
                        print("  ✓ Text removed - resetting")
                    last_said = ""

            # --- Process Results ---
            if detected:
                counted = Counter(detected)
                text_parts = []
                actual_text_content = ""  # Store the actual text

                for obj, count in counted.items():
                    if obj == "text":
                        # Use actual detected text instead of "some text"
                        if text_detected:
                            text_parts.append(f"text saying {text_detected}")
                            actual_text_content = text_detected
                        else:
                            text_parts.append("some text")
                    elif count > 1:
                        text_parts.append(f"{count} {obj}s")
                    else:
                        text_parts.append(obj)

                final_text = ", ".join(text_parts)
                comparison_key = ", ".join(sorted(text_parts))

                if DEBUG_MODE:
                    print(f"\n[{time.strftime('%H:%M:%S')}] DETECTION")
                    print(f"  Detected: {detected}")
                    print(f"  Final: '{final_text}'")
                    print(f"  Key: '{comparison_key}'")
                    print(f"  Last: '{last_said}'")
                    print(f"  Text count: {text_detection_count}")

                should_speak = (comparison_key != last_said)

                if should_speak:
                    processing_time = time.time() - detection_start
                    print(f"[{time.strftime('%H:%M:%S')}] {final_text} ({processing_time:.2f}s)")
                    if text_detected:
                        print(f" Detected text: '{text_detected}'")
                    
                    speak(f"I see {final_text}")
                    last_said = comparison_key
                elif DEBUG_MODE:
                    print(f"Same as before")
                else:
                 if last_said != "":
                    last_said = ""
                    processing_time = time.time() - detection_start
                    print(f"[{time.strftime('%H:%M:%S')}] Nothing detected ({processing_time:.2f}s)")
                    speak("Nothing detected")

            last_detection_time = current_time

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\nExiting...")
            break

except KeyboardInterrupt:
    print("\nInterrupted by user")

except Exception as e:
    print(f"\nError: {e}")
    import traceback
    traceback.print_exc()

finally:
    print("\nShutting down...")
    cap.release()
    cv2.destroyAllWindows()
    
    # Clean up pygame if used
    if TTS_METHOD == "gtts":
        try:
            pygame.mixer.quit()
        except:
            pass
    
    # Clean up any temp files
    try:
        import glob
        for f in glob.glob("temp_speech_*.mp3"):
            try:
                os.remove(f)
            except:
                pass
    except:
        pass
    
    print("Resources released")
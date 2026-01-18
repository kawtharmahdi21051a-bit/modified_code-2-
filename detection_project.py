
import cv2  # OpenCV for image processing
import time  # For time operations and delays
import subprocess  # To run system commands (camera commands)
import os  # For file operations
from ultralytics import YOLO  # YOLO object detection model
from collections import Counter  # To count duplicate detections
import pytesseract  # OCR for text detection
import re  # Regular expressions for text cleaning
import threading  # For running beeper in background

# Import GPIO for Raspberry Pi pins
try:
    import RPi.GPIO as GPIO  # GPIO library for Raspberry Pi pins
    GPIO_AVAILABLE = True
except ImportError:
    print("WARNING: RPi.GPIO not available - ultrasonic sensor disabled")
    print("Install with: pip install RPi.GPIO")
    GPIO_AVAILABLE = False

# Print header
print("="*60)
print("Detection System + Ultrasonic Distance Sensor")
print("="*60)

# -------------------------
# ULTRASONIC SENSOR CONFIGURATION
# -------------------------
ULTRASONIC_ENABLED = True  # Set to False to disable ultrasonic sensor

# GPIO Pin Numbers (BCM mode)
TRIG_PIN = 23  # GPIO 23 - Trigger pin (sends ultrasonic pulse)
ECHO_PIN = 24  # GPIO 24 - Echo pin (receives reflected pulse)
BUZZER_PIN = 25  # GPIO 25 - Buzzer/Speaker pin (makes beeping sound)

# Distance settings
WARNING_DISTANCE = 100  # centimeters (1 meter) - start beeping below this
MIN_DISTANCE = 20  # centimeters - minimum reliable distance
MAX_DISTANCE = 400  # centimeters - maximum sensor range

# Beeping settings
BEEP_DURATION = 0.1  # seconds - how long each beep lasts
MIN_BEEP_INTERVAL = 0.2  # seconds - fastest beeping (when very close)
MAX_BEEP_INTERVAL = 2.0  # seconds - slowest beeping (at warning distance)

# -------------------------
# CAMERA DETECTION CONFIGURATION
# -------------------------
MODEL_NAME = "yolov8n.pt"  # YOLO model file
FRAME_WIDTH = 640  # Camera image width
FRAME_HEIGHT = 480  # Camera image height
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence for detections
DETECTION_INTERVAL = 3.0  # Seconds between object detections
OCR_ENABLED = True  # Enable text detection
TTS_ENABLED = True  # Enable text-to-speech

# -------------------------
# FUNCTION: Setup GPIO pins
# -------------------------
def setup_gpio():
    """
    Initialize GPIO pins for ultrasonic sensor and buzzer
    Returns: True if successful, False if failed
    """
    if not GPIO_AVAILABLE or not ULTRASONIC_ENABLED:
        return False
    
    try:
        GPIO.setmode(GPIO.BCM)  # Use BCM pin numbering
        GPIO.setwarnings(False)  # Disable warnings
        
        # Setup ultrasonic sensor pins
        GPIO.setup(TRIG_PIN, GPIO.OUT)  # Trigger pin as output
        GPIO.setup(ECHO_PIN, GPIO.IN)  # Echo pin as input
        
        # Setup buzzer pin
        GPIO.setup(BUZZER_PIN, GPIO.OUT)  # Buzzer as output
        
        # Initialize pins to LOW (off)
        GPIO.output(TRIG_PIN, False)
        GPIO.output(BUZZER_PIN, False)
        
        time.sleep(0.1)  # Let sensor settle
        print("Ultrasonic sensor initialized successfully")
        print(f"  Trigger Pin: GPIO {TRIG_PIN}")
        print(f"  Echo Pin: GPIO {ECHO_PIN}")
        print(f"  Buzzer Pin: GPIO {BUZZER_PIN}")
        print(f"  Warning Distance: {WARNING_DISTANCE}cm (1 meter)")
        return True
    except Exception as e:
        print(f"Failed to initialize GPIO: {e}")
        return False

# -------------------------
# FUNCTION: Measure distance
# -------------------------
def get_distance():
    """
    Measures distance using ultrasonic sensor
    Returns: Distance in centimeters, or 999 if error/timeout
    
    How it works:
    1. Send 10 microsecond pulse to trigger pin
    2. Sensor sends ultrasonic pulse
    3. Pulse reflects off object and returns to echo pin
    4. Measure time between send and receive
    5. Distance = (time * speed_of_sound) / 2
    """
    if not GPIO_AVAILABLE or not ULTRASONIC_ENABLED:
        return 999  # Return "far away" if sensor disabled
    
    try:
        # Send 10us pulse to trigger pin
        GPIO.output(TRIG_PIN, True)
        time.sleep(0.00001)  # 10 microseconds
        GPIO.output(TRIG_PIN, False)
        
        # Wait for echo pin to go HIGH (pulse sent)
        pulse_start = time.time()
        timeout = pulse_start + 0.1  # 100ms timeout
        
        while GPIO.input(ECHO_PIN) == 0:
            pulse_start = time.time()
            if pulse_start > timeout:
                return 999  # Timeout = very far or error
        
        # Wait for echo pin to go LOW (pulse received)
        pulse_end = time.time()
        timeout = pulse_end + 0.1  # 100ms timeout
        
        while GPIO.input(ECHO_PIN) == 1:
            pulse_end = time.time()
            if pulse_end > timeout:
                return 999  # Timeout
        
        # Calculate distance
        # Speed of sound = 34300 cm/s
        # Divide by 2 because sound travels to object and back
        pulse_duration = pulse_end - pulse_start
        distance = pulse_duration * 17150  # (34300 / 2)
        distance = round(distance, 1)  # Round to 1 decimal place
        
        # Validate distance is in reasonable range
        if distance < MIN_DISTANCE or distance > MAX_DISTANCE:
            return 999  # Out of range
        
        return distance
    except Exception as e:
        print(f"Ultrasonic error: {e}")
        return 999

# -------------------------
# FUNCTION: Make beep sound
# -------------------------
def beep(duration=BEEP_DURATION):
    """
    Makes a beep sound using the buzzer
    Args:
        duration: How long to beep in seconds
    """
    if not GPIO_AVAILABLE or not ULTRASONIC_ENABLED:
        return
    
    try:
        GPIO.output(BUZZER_PIN, True)  # Turn buzzer ON
        time.sleep(duration)  # Wait
        GPIO.output(BUZZER_PIN, False)  # Turn buzzer OFF
    except:
        pass

# -------------------------
# FUNCTION: Calculate beep interval based on distance
# -------------------------
def calculate_beep_interval(distance):
    """
    Calculates how often to beep based on distance
    Closer = faster beeping
    Farther = slower beeping
    
    Args:
        distance: Distance in centimeters
    Returns: Interval between beeps in seconds
    """
    if distance >= WARNING_DISTANCE:
        return None  # Too far, no beeping
    
    # Linear interpolation between MIN and MAX intervals
    # Close (20cm) -> fast beeping (0.2s)
    # Far (100cm) -> slow beeping (2.0s)
    ratio = (distance - MIN_DISTANCE) / (WARNING_DISTANCE - MIN_DISTANCE)
    interval = MIN_BEEP_INTERVAL + (ratio * (MAX_BEEP_INTERVAL - MIN_BEEP_INTERVAL))
    
    return max(MIN_BEEP_INTERVAL, min(MAX_BEEP_INTERVAL, interval))

# -------------------------
# FUNCTION: Ultrasonic monitoring thread
# -------------------------
def ultrasonic_monitor():
    """
    Runs in background thread
    Continuously monitors distance and beeps when object is close
    This runs independently from the camera detection
    """
    last_beep_time = 0
    
    while running:  # Global variable, set to False to stop thread
        try:
            # Measure current distance
            distance = get_distance()
            
            # Calculate beep interval for this distance
            beep_interval = calculate_beep_interval(distance)
            
            # If object is within warning distance
            if beep_interval is not None:
                current_time = time.time()
                
                # Check if enough time passed since last beep
                if current_time - last_beep_time >= beep_interval:
                    # Make beep sound
                    beep()
                    last_beep_time = current_time
                    
                    # Print distance (optional, can comment out)
                    print(f"  [Ultrasonic] Object at {distance:.1f}cm - BEEPING")
            
            # Small delay before next measurement
            time.sleep(0.05)  # Check 20 times per second
            
        except Exception as e:
            print(f"Ultrasonic thread error: {e}")
            time.sleep(1)

# -------------------------
# CAMERA FUNCTIONS (same as before)
# -------------------------

def find_camera_command():
    """Discovers which camera command is available"""
    commands = ['rpicam-still', 'libcamera-still', 'raspistill']
    
    print("\nSearching for camera command...")
    
    for cmd in commands:
        try:
            result = subprocess.run(['which', cmd], 
                                  capture_output=True,
                                  text=True,
                                  timeout=2)
            
            if result.returncode == 0 and result.stdout.strip():
                path = result.stdout.strip()
                print(f"Found camera command: {cmd}")
                print(f"   Path: {path}")
                
                test = subprocess.run([cmd, '--version'], 
                                    capture_output=True,
                                    timeout=2)
                
                if test.returncode == 0:
                    print(f"   Command works!")
                    return cmd
                    
        except subprocess.TimeoutExpired:
            print(f"   {cmd} timed out")
        except Exception as e:
            print(f"   {cmd}: {e}")
            continue
    
    print("\nERROR: No working camera command found!")
    return None

def speak(text):
    """Speaks text using espeak"""
    if not TTS_ENABLED:
        return
    
    print(f"Speaking: {text}")
    
    try:
        subprocess.run(['espeak', '-s', '150', text], 
                      stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL,
                      check=False)
    except:
        pass

def capture_frame():
    """Captures image from Pi Camera"""
    temp_file = 'temp_frame.jpg'
    
    try:
        if os.path.exists(temp_file):
            os.remove(temp_file)
        
        if CAMERA_CMD == 'raspistill':
            cmd = [
                'raspistill',
                '-o', temp_file,
                '-w', str(FRAME_WIDTH),
                '-h', str(FRAME_HEIGHT),
                '-t', '500',
                '-n'
            ]
        else:
            cmd = [
                CAMERA_CMD,
                '-o', temp_file,
                '--width', str(FRAME_WIDTH),
                '--height', str(FRAME_HEIGHT),
                '--timeout', '500',
                '-n'
            ]
        
        result = subprocess.run(cmd, 
                              capture_output=True,
                              timeout=3)
        
        if result.returncode != 0:
            return None
        
        if os.path.exists(temp_file):
            frame = cv2.imread(temp_file)
            return frame
        else:
            return None
            
    except:
        return None

def clean_text(text):
    """Cleans OCR text"""
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = ' '.join(text.split())
    if len(text) >= 4 and any(c.isalpha() for c in text):
        return text
    return ""

def detect_text(frame):
    """Detects text in image using OCR"""
    if not OCR_ENABLED:
        return ""
    
    try:
        h, w = frame.shape[:2]
        roi = frame[h//3:2*h//3, w//3:2*w//3]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        text = pytesseract.image_to_string(binary, config='--psm 6').strip()
        return clean_text(text)
    except:
        return ""

# -------------------------
# MAIN PROGRAM
# -------------------------

# Find camera command
CAMERA_CMD = find_camera_command()
if CAMERA_CMD is None:
    print("\nCannot continue without camera")
    exit()

# Load YOLO model
print("\nLoading YOLO model...")
try:
    model = YOLO(MODEL_NAME)
    model.to('cpu')
    print("Model ready")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Test camera
print("\nTesting camera...")
test_frame = capture_frame()
if test_frame is None:
    print("Camera test failed")
    exit()
else:
    print(f"Camera works! ({test_frame.shape[1]}x{test_frame.shape[0]} pixels)")

# Setup GPIO for ultrasonic sensor
sensor_active = setup_gpio()

# Start ultrasonic monitoring thread
running = True  # Global flag to control thread
ultrasonic_thread = None

if sensor_active:
    ultrasonic_thread = threading.Thread(target=ultrasonic_monitor, daemon=True)
    ultrasonic_thread.start()
    print("\nUltrasonic monitoring started in background")
else:
    print("\nUltrasonic sensor disabled")

# Print status
print("\n" + "="*60)
print("SYSTEM RUNNING - Press Ctrl+C to stop")
print("="*60)
print(f"Model: {MODEL_NAME}")
print(f"Detection Interval: {DETECTION_INTERVAL} seconds")
print(f"OCR: {'Enabled' if OCR_ENABLED else 'Disabled'}")
print(f"TTS: {'Enabled' if TTS_ENABLED else 'Disabled'}")
print(f"Ultrasonic: {'Enabled' if sensor_active else 'Disabled'}")
print("="*60 + "\n")

# Initialize variables
last_said = ""
last_detection_time = time.time()
detection_count = 0
text_detection_count = 0

# Main detection loop
try:
    while True:
        current_time = time.time()
        
        if current_time - last_detection_time >= DETECTION_INTERVAL:
            detection_start = time.time()
            detection_count += 1
            
            print(f"\nDetection #{detection_count}...")
            
            frame = capture_frame()
            
            if frame is None:
                print("Failed to capture image, retrying...")
                time.sleep(1)
                continue
            
            detected = []
            
            # YOLO detection
            results = model.predict(
                frame,
                verbose=False,
                conf=CONFIDENCE_THRESHOLD,
                device='cpu'
            )
            
            names = results[0].names
            seen = set()
            
            for box in results[0].boxes:
                cls = int(box.cls[0])
                label = names[cls]
                if label not in seen:
                    detected.append(label)
                    seen.add(label)
            
            # OCR detection
            text_detected = ""
            has_text = False
            
            if OCR_ENABLED and (detection_count % 2 == 0):
                text_detected = detect_text(frame)
                if text_detected:
                    detected.append("text")
                    has_text = True
                    text_detection_count += 1
                else:
                    if text_detection_count > 0:
                        text_detection_count -= 1
            
            if not has_text and "text" in last_said:
                if text_detection_count == 0:
                    last_said = ""
            
            # Process results
            if detected:
                counted = Counter(detected)
                text_parts = []
                
                for obj, count in counted.items():
                    if obj == "text":
                        if text_detected:
                            text_parts.append(f"text saying {text_detected}")
                        else:
                            text_parts.append("some text")
                    elif count > 1:
                        text_parts.append(f"{count} {obj}s")
                    else:
                        text_parts.append(obj)
                
                final_text = ", ".join(text_parts)
                comparison_key = ", ".join(sorted(text_parts))
                
                if comparison_key != last_said:
                    processing_time = time.time() - detection_start
                    print(f"DETECTED [{time.strftime('%H:%M:%S')}]: {final_text} ({processing_time:.2f}s)")
                    
                    if text_detected:
                        print(f"   Text content: '{text_detected}'")
                    
                    speak(f"I see {final_text}")
                    last_said = comparison_key
                else:
                    print(f"Same as before")
            else:
                if last_said != "":
                    print(f"NOTHING [{time.strftime('%H:%M:%S')}]")
                    last_said = ""
            
            last_detection_time = current_time
        
        time.sleep(0.5)

except KeyboardInterrupt:
    print("\n\nStopped by user")

finally:
    # Stop ultrasonic thread
    running = False
    if ultrasonic_thread:
        ultrasonic_thread.join(timeout=2)
    
    # Cleanup GPIO
    if GPIO_AVAILABLE and ULTRASONIC_ENABLED:
        GPIO.cleanup()
        print("GPIO cleaned up")
    
    # Delete temp files
    temp_files = ['temp_frame.jpg'] + [f for f in os.listdir('.') if f.startswith('temp_speech_')]
    for f in temp_files:
        try:
            if os.path.exists(f):
                os.remove(f)
        except:
            pass
    
    print(f"Completed - {detection_count} detections performed")
    print("Goodbye!")

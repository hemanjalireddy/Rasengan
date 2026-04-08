import cv2
import mediapipe as mp
import math
import os
import urllib.request
import numpy as np
import pygame

# ---------------------------------------------------------
# 1. SETUP: AI Model & Pygame Audio
# ---------------------------------------------------------
pygame.mixer.init()
SOUND_PATH = "naruto-rasenganshippuden-mp3cut.mp3"
sound_loaded = os.path.exists(SOUND_PATH)
if sound_loaded:
    rasengan_sound = pygame.mixer.Sound(SOUND_PATH)
else:
    print(f"⚠️ Warning: Could not find '{SOUND_PATH}'. Sound effects disabled.")

IMAGE_PATH = "rasengan.png"
image_loaded = os.path.exists(IMAGE_PATH)
if image_loaded:
    rasengan_img_base = cv2.imread(IMAGE_PATH, cv2.IMREAD_UNCHANGED)
else:
    print(f"⚠️ Warning: Could not find '{IMAGE_PATH}'. Falling back to drawn circles.")

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Downloading the MediaPipe Hand Landmarker AI model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2 # We still let it detect up to 2, but we only use the first one
)

# ---------------------------------------------------------
# 2. HELPER FUNCTION: Alpha Blending
# ---------------------------------------------------------
def overlay_transparent(bg_img, img_to_overlay_t, x, y):
    bg_img = bg_img.copy()
    h, w = img_to_overlay_t.shape[0], img_to_overlay_t.shape[1]
    
    y_offset = int(y - h / 2)
    x_offset = int(x - w / 2)
    
    y1, y2 = max(0, y_offset), min(bg_img.shape[0], y_offset + h)
    x1, x2 = max(0, x_offset), min(bg_img.shape[1], x_offset + w)
    
    y1o, y2o = max(0, -y_offset), min(h, h - (y_offset + h - bg_img.shape[0]))
    x1o, x2o = max(0, -x_offset), min(w, w - (x_offset + w - bg_img.shape[1]))
    
    if y1 >= y2 or x1 >= x2 or y1o >= y2o or x1o >= x2o:
        return bg_img
    
    alpha_s = img_to_overlay_t[y1o:y2o, x1o:x2o, 3] / 255.0
    alpha_l = 1.0 - alpha_s
    
    for c in range(0, 3):
        bg_img[y1:y2, x1:x2, c] = (alpha_s * img_to_overlay_t[y1o:y2o, x1o:x2o, c] +
                                   alpha_l * bg_img[y1:y2, x1:x2, c])
    return bg_img

# ---------------------------------------------------------
# 3. MAIN LOOP
# ---------------------------------------------------------
cap = cv2.VideoCapture(0)
timestamp_ms = 0
rotation_angle = 0
is_sound_playing = False

print("Jutsu activated! Show your hand to the camera. Press 'q' to quit.")


with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        success, img = cap.read()
        if not success:
            break
            
        img = cv2.flip(img, 1)
        h, w, c = img.shape
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)
        
        timestamp_ms += 1
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        hands_count = len(results.hand_landmarks)
        # Reverted back to triggering on 1 or more hands
        rasengan_active = (hands_count >= 1)

        # Handle Audio State
        if rasengan_active and sound_loaded and not is_sound_playing:
            rasengan_sound.play(-1)
            is_sound_playing = True
        elif not rasengan_active and sound_loaded and is_sound_playing:
            rasengan_sound.stop()
            is_sound_playing = False

        # Handle Visuals
        if rasengan_active:
            # --- CINEMATIC BACKGROUND EFFECT ---
            # Darkens the entire webcam feed to 40% brightness 
            # cv2.convertScaleAbs is incredibly fast for manipulating lighting
            img = cv2.convertScaleAbs(img, alpha=0.4, beta=0)

            # --- Hand Calculations (Using the first detected hand) ---
            wrist = results.hand_landmarks[0][0]
            mid_mcp = results.hand_landmarks[0][9]
            
            cx_wrist, cy_wrist = int(wrist.x * w), int(wrist.y * h)
            cx_mid, cy_mid = int(mid_mcp.x * w), int(mid_mcp.y * h)
            
            palm_cx = (cx_wrist + cx_mid) // 2
            palm_cy = (cy_wrist + cy_mid) // 2
            
            # Size calculation based on ONE hand's wrist-to-knuckle distance
            hand_size = int(math.hypot(cx_mid - cx_wrist, cy_mid - cy_wrist))
            target_size = int(hand_size * 2.5) 

            if target_size > 10: 
                if image_loaded:
                    # Resize and Rotate
                    resized_img = cv2.resize(rasengan_img_base, (target_size, target_size))
                    center = (target_size // 2, target_size // 2)
                    rot_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
                    rotated_img = cv2.warpAffine(resized_img, rot_matrix, (target_size, target_size), flags=cv2.INTER_LINEAR)
                    
                    rotation_angle = (rotation_angle + 15) % 360
                    
                    # Overlay onto the DARK background
                    img = overlay_transparent(img, rotated_img, palm_cx, palm_cy)
                    
                else:
                    # Fallback to drawn circles
                    radius = int(hand_size * 1.2)
                    cv2.circle(img, (palm_cx, palm_cy), radius + 15, (255, 200, 100), 4)
                    cv2.circle(img, (palm_cx, palm_cy), radius, (255, 150, 50), 8)
                    cv2.circle(img, (palm_cx, palm_cy), int(radius * 0.6), (255, 255, 200), -1)

        cv2.imshow("Rasengan Jutsu", img)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

if sound_loaded:
    rasengan_sound.stop()
cap.release()
cv2.destroyAllWindows()
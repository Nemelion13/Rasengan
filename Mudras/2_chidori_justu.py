import cv2
import mediapipe as mp
import numpy as np
import math
import time
import random
import os
import joblib
import pygame

# --- CONFIGURATION ---
MODEL_PATH = "mudra_model.pkl"
SOUND_PATH = os.path.join("Assets", "Sounds", "Chidori.wav")
SEQUENCE_CIBLE = ["BOEUF", "LIEVRE", "SINGE"]
CONFIDENCE_THRESHOLD = 0.95

# --- CHARGEMENT DU MODELE IA ---
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Modèle '{MODEL_PATH}' introuvable. Lance d'abord '1_train_mudras.py'.")

saved_data = joblib.load(MODEL_PATH)
clf = saved_data["model"]
CLASSES = saved_data["classes"]

# --- INITIALISATION AUDIO ---
pygame.mixer.init()
chidori_sound = pygame.mixer.Sound(SOUND_PATH) if os.path.exists(SOUND_PATH) else None
if chidori_sound is None:
    print(f"[Info] Audio '{SOUND_PATH}' introuvable (mode muet).")

# --- INITIALISATION MEDIAPIPE ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


def extract_two_hands_features(hand_results):
    """Même extraction normalisée que lors de l'entraînement."""
    if not hand_results.multi_hand_landmarks:
        return None

    sorted_hands = sorted(
        hand_results.multi_hand_landmarks,
        key=lambda h: h.landmark[0].x
    )

    if len(sorted_hands) >= 2:
        ref_x = (sorted_hands[0].landmark[0].x + sorted_hands[1].landmark[0].x) / 2.0
        ref_y = (sorted_hands[0].landmark[0].y + sorted_hands[1].landmark[0].y) / 2.0
        ref_z = (sorted_hands[0].landmark[0].z + sorted_hands[1].landmark[0].z) / 2.0
    else:
        ref_x = sorted_hands[0].landmark[0].x
        ref_y = sorted_hands[0].landmark[0].y
        ref_z = sorted_hands[0].landmark[0].z

    p0 = sorted_hands[0].landmark[0]
    p9 = sorted_hands[0].landmark[9]
    scale = np.linalg.norm([p9.x - p0.x, p9.y - p0.y, p9.z - p0.z]) + 1e-6

    features = []
    for hand_idx in range(2):
        if hand_idx < len(sorted_hands):
            lm = sorted_hands[hand_idx].landmark
            for pt in lm:
                features.extend([
                    (pt.x - ref_x) / scale,
                    (pt.y - ref_y) / scale,
                    (pt.z - ref_z) / scale
                ])
        else:
            features.extend([0.0] * 63)

    return np.array(features, dtype=np.float32).reshape(1, -1)


class JutsuComboTracker:
    """Machine à états validant la séquence de signes dans le temps."""
    def __init__(self, sequence, hold_time=0.25, timeout=3.5):
        self.sequence = sequence
        self.hold_time = hold_time
        self.timeout = timeout
        self.step = 0
        self.current_sign = None
        self.sign_start_time = 0.0
        self.last_valid_time = 0.0
        self.unlocked = False

    def update(self, detected_sign):
        now = time.time()
        if self.unlocked:
            return True

        if self.step > 0 and (now - self.last_valid_time > self.timeout):
            self.reset()

        expected = self.sequence[self.step]
        if detected_sign == expected:
            if self.current_sign != detected_sign:
                self.current_sign = detected_sign
                self.sign_start_time = now
            elif (now - self.sign_start_time) >= self.hold_time:
                self.step += 1
                self.last_valid_time = now
                self.current_sign = None
                if self.step == len(self.sequence):
                    self.unlocked = True
        else:
            self.current_sign = None

        return self.unlocked

    def reset(self):
        self.step = 0
        self.current_sign = None
        self.unlocked = False


def draw_lightning_bolt(overlay, start_pt, end_pt, segments=6, jitter=15, thickness=2):
    """Dessine un éclair électrique brisé (halo bleu-violet + cœur blanc)."""
    pts = [start_pt]
    dx = (end_pt[0] - start_pt[0]) / segments
    dy = (end_pt[1] - start_pt[1]) / segments

    for i in range(1, segments):
        px = int(start_pt[0] + dx * i + random.randint(-jitter, jitter))
        py = int(start_pt[1] + dy * i + random.randint(-jitter, jitter))
        pts.append((px, py))
    pts.append(end_pt)

    for i in range(len(pts) - 1):
        cv2.line(overlay, pts[i], pts[i + 1], (255, 10, 200), thickness + 3)
        cv2.line(overlay, pts[i], pts[i + 1], (255, 255, 255), max(1, thickness - 1))


def draw_chidori(overlay, cx, cy, radius):
    """Dessine le noyau instable et les décharges électriques du Chidori."""
    if radius < 10:
        return

    # Halo électrique irrégulier
    pulse = random.uniform(0.9, 1.15)
    cv2.circle(overlay, (cx, cy), int(radius * 0.95 * pulse), (255, 120, 20), -1)
    cv2.circle(overlay, (cx, cy), int(radius * 0.45 * pulse), (255, 240, 200), -1)
    cv2.circle(overlay, (cx, cy), int(radius * 0.22), (255, 255, 255), -1)

    # 10 à 14 éclairs jaillissant dans toutes les directions
    for _ in range(random.randint(10, 14)):
        theta = random.uniform(0, 2 * math.pi)
        r_start = radius * random.uniform(0.1, 0.4)
        r_end = radius * random.uniform(1.3, 2.2)

        sx = int(cx + r_start * math.cos(theta))
        sy = int(cy + r_start * math.sin(theta))
        ex = int(cx + r_end * math.cos(theta + random.uniform(-0.5, 0.5)))
        ey = int(cy + r_end * math.sin(theta + random.uniform(-0.5, 0.5)))

        draw_lightning_bolt(
            overlay, (sx, sy), (ex, ey),
            segments=5, jitter=max(6, int(radius * 0.22)), thickness=2
        )


# --- BOUCLE PRINCIPALE ---
cap = cv2.VideoCapture(0)
tracker = JutsuComboTracker(SEQUENCE_CIBLE, hold_time=0.25, timeout=3.5)
chidori_was_active = False

print("Enchaîne : BOEUF -> LIEVRE -> SINGE, puis ouvre la main droite ! ('q' pour quitter)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # 1. Prédiction du signe actuel
    detected_sign = "NEUTRE"
    feats = extract_two_hands_features(results)
    if feats is not None:
        probs = clf.predict_proba(feats)[0]
        best_idx = int(np.argmax(probs))
        if probs[best_idx] >= CONFIDENCE_THRESHOLD:
            detected_sign = CLASSES[best_idx]

    # 2. Mise à jour du combo
    is_unlocked = tracker.update(detected_sign)

    # 3. Affichage HUD (Progression des signes)
    cv2.rectangle(frame, (15, 15), (480, 95), (20, 20, 20), -1)
    cv2.putText(frame, f"Signe detecte : {detected_sign}", (25, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)

    if not is_unlocked:
        expected = SEQUENCE_CIBLE[tracker.step]
        prog_text = f"Combo ({tracker.step}/{len(SEQUENCE_CIBLE)}) -> Attendu : {expected}"
        cv2.putText(frame, prog_text, (25, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2)
    else:
        cv2.putText(frame, "CHIDORI DEBLOQUE ! Ouvre la main gauche", (25, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 150, 50), 2)

    # 4. Déclenchement du Chidori dans la main gauche
    chidori_layer = np.zeros_like(frame)
    chidori_active_now = False

    if is_unlocked and results.multi_hand_landmarks and results.multi_handedness:
        for hand_lm, hand_info in zip(results.multi_hand_landmarks, results.multi_handedness):
            # Correction effet miroir
            raw_label = hand_info.classification[0].label
            real_hand = "Right" if raw_label == "Left" else "Left"

            if real_hand == "Left":
                lm = hand_lm.landmark
                wx, wy = int(lm[0].x * w), int(lm[0].y * h)
                mx, my = int(lm[9].x * w), int(lm[9].y * h)
                palm_size = math.hypot(mx - wx, my - wy)

                # Main ouverte = Chidori actif
                if lm[12].y * h < my:
                    chidori_active_now = True
                    cx, cy = mx, int(my - palm_size * 0.3)
                    draw_chidori(chidori_layer, cx, cy, int(palm_size * 0.7))
                elif chidori_was_active:
                    # Si l'utilisateur ferme le poing après activation, reset du combo
                    tracker.reset()

    # Gestion audio (front montant / descendant)
    if chidori_active_now and not chidori_was_active:
        if chidori_sound:
            chidori_sound.play(loops=-1)
    elif not chidori_active_now and chidori_was_active:
        if chidori_sound:
            chidori_sound.fadeout(250)
    chidori_was_active = chidori_active_now

    # Fusion lumineuse
    if np.any(chidori_layer):
        glow = cv2.GaussianBlur(chidori_layer, (31, 31), 0)
        frame = cv2.add(frame, glow)
        frame = cv2.addWeighted(frame, 1.0, chidori_layer, 0.85, 0)

    cv2.imshow("Chidori Combo System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

pygame.mixer.quit()
cap.release()
cv2.destroyAllWindows()
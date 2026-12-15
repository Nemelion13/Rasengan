import cv2
import mediapipe as mp
import numpy as np
import math
import time
import random
import os
import pygame

# --- INITIALISATION AUDIO (PYGAME) ---
pygame.mixer.init()
SOUND_DIR = os.path.join("Assets", "Sounds")
def load_sound(path):
    if os.path.exists(path):
        return pygame.mixer.Sound(path)
    print(f"[Info] Fichier audio '{path}' introuvable (mode muet pour cet effet).")
    return None

rasengan_sound = load_sound(os.path.join(SOUND_DIR, "rasengan.wav"))
sharingan_sound = load_sound(os.path.join(SOUND_DIR, "sharingan.wav"))

# --- INITIALISATION MEDIAPIPE ---
mp_hands = mp.solutions.hands
PINKY_TIP = mp_hands.HandLandmark.PINKY_TIP  # Point 20 (bout de l'auriculaire)
mp_face_mesh = mp.solutions.face_mesh

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Style maillage polygonal fin (Cyan holographique)
mesh_spec = mp_drawing.DrawingSpec(color=(255, 220, 0), thickness=1, circle_radius=0)

# Style contours principaux : yeux, sourcils, lèvres, ovale (Bleu électrique / Blanc)
contour_spec = mp_drawing.DrawingSpec(color=(255, 255, 180), thickness=1, circle_radius=1)

# Style iris (Vert néon ou Rouge cybernétique)
iris_spec = mp_drawing.DrawingSpec(color=(0, 255, 150), thickness=1, circle_radius=1)

LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]


def create_sharingan_texture(size=200, angle=0):
    """Génère procéduralement un Sharingan à 3 tomoe qui tourne."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    center = (size // 2, size // 2)
    radius = size // 2 - 2

    cv2.circle(img, center, radius, (0, 0, 210), -1)
    cv2.circle(img, center, radius, (10, 10, 10), max(2, size // 25))

    tomoe_ring_r = int(radius * 0.55)
    cv2.circle(img, center, tomoe_ring_r, (20, 20, 20), max(1, size // 50))
    cv2.circle(img, center, int(radius * 0.22), (10, 10, 10), -1)

    for i in range(3):
        theta = math.radians(angle + i * 120)
        tx = int(center[0] + tomoe_ring_r * math.cos(theta))
        ty = int(center[1] + tomoe_ring_r * math.sin(theta))
        tomoe_r = max(3, int(radius * 0.13))
        cv2.circle(img, (tx, ty), tomoe_r, (10, 10, 10), -1)

        tail_angle = theta + math.radians(45)
        tail_x = int(tx + tomoe_r * 1.3 * math.cos(tail_angle))
        tail_y = int(ty + tomoe_r * 1.3 * math.sin(tail_angle))
        cv2.line(img, (tx, ty), (tail_x, tail_y), (10, 10, 10), max(2, tomoe_r // 2))

    return img


def apply_sharingan(frame, landmarks, eye_contour_idx, iris_center_idx, iris_edge_idx, angle):
    """Incruste le Sharingan uniquement à l'intérieur des paupières."""
    h, w, _ = frame.shape

    cx = int(landmarks[iris_center_idx].x * w)
    cy = int(landmarks[iris_center_idx].y * h)
    ex = int(landmarks[iris_edge_idx].x * w)
    ey = int(landmarks[iris_edge_idx].y * h)

    iris_radius = int(math.hypot(ex - cx, ey - cy))
    if iris_radius < 4:
        return frame

    eye_pts = np.array([
        [int(landmarks[idx].x * w), int(landmarks[idx].y * h)]
        for idx in eye_contour_idx
    ], dtype=np.int32)

    eyelid_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(eyelid_mask, [eye_pts], 255)

    diameter = iris_radius * 2
    sharingan = create_sharingan_texture(size=diameter, angle=angle)

    iris_mask = np.zeros((diameter, diameter), dtype=np.uint8)
    cv2.circle(iris_mask, (iris_radius, iris_radius), iris_radius, 255, -1)

    x1, y1 = max(0, cx - iris_radius), max(0, cy - iris_radius)
    x2, y2 = min(w, cx + iris_radius), min(h, cy + iris_radius)
    if x2 <= x1 or y2 <= y1:
        return frame

    sx1, sy1 = x1 - (cx - iris_radius), y1 - (cy - iris_radius)
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)

    local_eyelid_mask = eyelid_mask[y1:y2, x1:x2]
    local_iris_mask = iris_mask[sy1:sy2, sx1:sx2]
    final_mask = cv2.bitwise_and(local_eyelid_mask, local_iris_mask)

    alpha = (final_mask.astype(float) / 255.0) * 0.78
    alpha = np.expand_dims(alpha, axis=-1)

    roi = frame[y1:y2, x1:x2].astype(float)
    fg = sharingan[sy1:sy2, sx1:sx2].astype(float)
    frame[y1:y2, x1:x2] = (fg * alpha + roi * (1.0 - alpha)).astype(np.uint8)

    return frame


def draw_lightning_arc(overlay, start_pt, end_pt, segments=6, jitter=12, thickness=2):
    """Trace un éclair brisé aléatoire entre deux points."""
    pts = [start_pt]
    dx = (end_pt[0] - start_pt[0]) / segments
    dy = (end_pt[1] - start_pt[1]) / segments

    for i in range(1, segments):
        px = int(start_pt[0] + dx * i + random.randint(-jitter, jitter))
        py = int(start_pt[1] + dy * i + random.randint(-jitter, jitter))
        pts.append((px, py))

    pts.append(end_pt)

    for i in range(len(pts) - 1):
        # Halo bleu électrique externe
        cv2.line(overlay, pts[i], pts[i + 1], (255, 160, 40), thickness + 2)
        # Cœur blanc pur de l'éclair
        cv2.line(overlay, pts[i], pts[i + 1], (255, 255, 255), max(1, thickness - 1))

BLEU_PROFOND = (255, 110, 0)  # Bleu pour le rasengan main droite
VIOLET = (180, 0, 100)        # Violet pour rasengan une fusion de rasengan
ROUGE = (10, 10, 210) # rouge pour le rasengan main gauche
def draw_rasengan(overlay, cx, cy, radius, angle,color):
    """Dessine le Rasengan entouré d'arcs électriques crépitants."""
    if radius < 10:
        return

    # 1. Halo externe bleu profond
    cv2.circle(overlay, (cx, cy), int(radius * 1.15), color, -1)

    # 2. Flux de chakra en rotation
    for i in range(6):
        rot = angle * (1.5 if i % 2 == 0 else -1.2) + i * 30
        axes = (int(radius * 0.85), int(radius * (0.25 + (i % 3) * 0.15)))
        cv2.ellipse(overlay, (cx, cy), axes, rot, 0, 260, (255, 220, 120), max(2, radius // 18))

    # 3. Noyau énergétique blanc-cyan
    cv2.circle(overlay, (cx, cy), int(radius * 0.45), (255, 245, 200), -1)
    cv2.circle(overlay, (cx, cy), int(radius * 0.25), (255, 255, 255), -1)

    # 4. Arcs électriques aléatoires autour de la sphère (5 à 8 éclairs par frame)
    num_arcs = random.randint(5, 8)
    for _ in range(num_arcs):
        theta_start = random.uniform(0, 2 * math.pi)
        r_start = radius * random.uniform(0.4, 0.8)
        sx = int(cx + r_start * math.cos(theta_start))
        sy = int(cy + r_start * math.sin(theta_start))

        # L'éclair jaillit vers l'extérieur ou saute vers un autre point de la sphère
        theta_end = theta_start + random.uniform(-0.8, 0.8)
        r_end = radius * random.uniform(1.25, 1.75)
        ex = int(cx + r_end * math.cos(theta_end))
        ey = int(cy + r_end * math.sin(theta_end))

        jitter_val = max(4, int(radius * 0.16))
        draw_lightning_arc(overlay, (sx, sy), (ex, ey), segments=5, jitter=jitter_val, thickness=2)


# --- BOUCLE PRINCIPALE ---
cap = cv2.VideoCapture(0)
start_time = time.time()

# États précédents pour ne déclencher le son qu'à l'apparition (front montant)
rasengan_was_active = False
sharingan_was_active = False

print("Appuie sur 'q' pour quitter.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    elapsed = time.time() - start_time
    sharingan_angle = (elapsed * 180) % 360
    rasengan_angle = (elapsed * 720) % 360

    # 1. TRAITEMENT DU SHARINGAN
    face_results = face_mesh.process(rgb_frame)
    sharingan_active_now = False
    hud_layer = np.zeros_like(frame)
    if face_results.multi_face_landmarks:
        sharingan_active_now = True
        for face_landmarks in face_results.multi_face_landmarks:
            lm = face_landmarks.landmark
            frame = apply_sharingan(frame, lm, LEFT_EYE_CONTOUR, 468, 469, sharingan_angle)
            frame = apply_sharingan(frame, lm, RIGHT_EYE_CONTOUR, 473, 474, sharingan_angle)

            # 1. Maillage triangulaire complet (468 triangles - effet scan 3D)
            mp_drawing.draw_landmarks(
                image=hud_layer,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,  # Pas de gros points sur chaque sommet
                connection_drawing_spec=mesh_spec
            )

            # 2. Contours structurels nets (ovale du visage, lèvres, yeux, sourcils)
            mp_drawing.draw_landmarks(
                image=hud_layer,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=contour_spec
            )

            # 3. Cercles de ciblage autour des iris
            mp_drawing.draw_landmarks(
                image=hud_layer,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=iris_spec
            )   

    # Fusion holographique (halo lumineux + lignes nettes semi-transparentes)
    if np.any(hud_layer):
        hud_glow = cv2.GaussianBlur(hud_layer, (15, 15), 0)
        frame = cv2.addWeighted(frame, 1.0, hud_glow, 0.6, 0)
        frame = cv2.addWeighted(frame, 1.0, hud_layer, 0.45, 0)

    # Déclenchement sonore du Sharingan à l'apparition du visage
    if sharingan_active_now and not sharingan_was_active and sharingan_sound:
        sharingan_sound.play()
    sharingan_was_active = sharingan_active_now

    # 2. TRAITEMENT DU RASENGAN + ÉCLAIRS
    hand_results = hands.process(rgb_frame)
    rasengan_layer = np.zeros_like(frame)
    rasengan_active_now = False
    hands_by_side = {}

    # ÉTAPE A : On collecte d'abord toutes les mains visibles dans le dictionnaire
    if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
        for hand_landmarks, hand_handedness in zip(
            hand_results.multi_hand_landmarks,
            hand_results.multi_handedness
        ):
            raw_label = hand_handedness.classification[0].label
            # Correction de l'inversion due à cv2.flip(frame, 1)
            real_hand = "Right" if raw_label == "Left" else "Left"
            hands_by_side[real_hand] = hand_landmarks.landmark

    # ÉTAPE B : On vérifie si les deux auriculaires sont rapprochés (fusion violette)
    pinkies_close = False
    if "Left" in hands_by_side and "Right" in hands_by_side:
        left_pinky = hands_by_side["Left"][PINKY_TIP]
        right_pinky = hands_by_side["Right"][PINKY_TIP]

        lpx, lpy = int(left_pinky.x * w), int(left_pinky.y * h)
        rpx, rpy = int(right_pinky.x * w), int(right_pinky.y * h)
        dist_pinky = math.dist((lpx, lpy), (rpx, rpy))

        # Taille de référence sur la main gauche
        l_lm = hands_by_side["Left"]
        ref_palm = math.hypot(
            int(l_lm[9].x * w) - int(l_lm[0].x * w),
            int(l_lm[9].y * h) - int(l_lm[0].y * h)
        )

        # Seuil ~1.2 : vrai uniquement quand les petits doigts sont proches
        if ref_palm > 0 and (dist_pinky / ref_palm) < 1.2:
            pinkies_close = True

    # ÉTAPE C : Dessin des Rasengan pour chaque main ouverte
    for hand_side_label, lm in hands_by_side.items():
        wx, wy = int(lm[0].x * w), int(lm[0].y * h)  # Poignet
        mx, my = int(lm[9].x * w), int(lm[9].y * h)  # Base du majeur
        palm_size = math.hypot(mx - wx, my - wy)

        tip_y = lm[12].y * h  # Bout du majeur
        if tip_y < my:
            rasengan_active_now = True
            rx = mx
            ry = int(my - palm_size * 0.35)
            radius = int(palm_size * 0.65)

            if pinkies_close:
                draw_rasengan(rasengan_layer, rx, ry, radius, rasengan_angle, VIOLET)
            elif hand_side_label == "Right":
                draw_rasengan(rasengan_layer, rx, ry, radius, rasengan_angle, BLEU_PROFOND)
            elif hand_side_label == "Left":
                draw_rasengan(rasengan_layer, rx, ry, radius, rasengan_angle, ROUGE)

    # Déclenchement sonore du Rasengan dès que la main s'ouvre
    if rasengan_active_now and not rasengan_was_active:
        if rasengan_sound:
            rasengan_sound.play(loops=-1)  # Boucle tant que le Rasengan est maintenu
    elif not rasengan_active_now and rasengan_was_active:
        if rasengan_sound:
            rasengan_sound.fadeout(300)    # Fondu sonore fluide quand tu refermes la main
    rasengan_was_active = rasengan_active_now

    # Fusion lumineuse (Glow + tracés nets)
    if np.any(rasengan_layer):
        glow = cv2.GaussianBlur(rasengan_layer, (35, 35), 0)
        frame = cv2.add(frame, glow)
        frame = cv2.addWeighted(frame, 1.0, rasengan_layer, 0.75, 0)

    cv2.imshow("Naruto FX - Rasengan Electrique & Sharingan", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

pygame.mixer.quit()
cap.release()
cv2.destroyAllWindows()
import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

# --- CONFIGURATION ---
CLASSES = {
    0: "NEUTRE",
    1: "BOEUF",
    2: "LIEVRE",
    3: "SINGE"
}
MODEL_PATH = "mudra_model.pkl"
PREP_SECONDS = 3.0       # Temps pour placer tes deux mains après l'appui
SAMPLES_PER_BURST = 100  # Nombre de frames enregistrées automatiquement

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


def extract_two_hands_features(hand_results):
    """Extrait les 126 coordonnées normalisées des deux mains."""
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

    return np.array(features, dtype=np.float32)


# --- BOUCLE DE CAPTURE AUTOMATIQUE ---
cap = cv2.VideoCapture(0)
X_data = []
y_data = []

# États du minuteur de capture
state = "IDLE"          # "IDLE", "COUNTDOWN", ou "RECORDING"
target_class = None
countdown_start = 0.0
recorded_in_burst = 0

print("=== STUDIO D'ENTRAINEMENT (MODE MAINS LIBRES) ===")
print("Appuie 1 fois sur [0], [1], [2] ou [3] -> Tu as 3s pour placer tes mains.")
print("Appuie sur [T] pour entrainer | [R] pour reinitialiser | [Q] pour quitter.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_lm in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

    key = cv2.waitKey(1) & 0xFF

    # Déclenchement d'une session de capture si au repos
    if state == "IDLE" and key in [ord('0'), ord('1'), ord('2'), ord('3')]:
        target_class = int(chr(key))
        state = "COUNTDOWN"
        countdown_start = time.time()
        recorded_in_burst = 0

    elif key == ord('r') and state == "IDLE":
        X_data.clear()
        y_data.clear()
        print("[Info] Données effacées.")

    elif key == ord('t') and state == "IDLE":
        if len(set(y_data)) < 2:
            print("[Erreur] Enregistre au moins 2 classes différentes avant d'entraîner !")
        else:
            print("Entraînement du modèle en cours...")
            X_arr = np.array(X_data)
            y_arr = np.array(y_data)
            X_train, X_test, y_train, y_test = train_test_split(
                X_arr, y_arr, test_size=0.2, random_state=42, stratify=y_arr
            )

            clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
            clf.fit(X_train, y_train)
            acc = clf.score(X_test, y_test)

            joblib.dump({"model": clf, "classes": CLASSES}, MODEL_PATH)
            print(f"[Succès] Modèle sauvegardé dans '{MODEL_PATH}' (Précision : {acc*100:.1f}%)")

    elif key == ord('q'):
        break

    # Gestion des états du compte à rebours et de la capture
    if state == "COUNTDOWN":
        remaining = PREP_SECONDS - (time.time() - countdown_start)
        if remaining > 0:
            msg = f"PLACE TES MAINS ({CLASSES[target_class]}) : {remaining:.1f}s"
            cv2.putText(frame, msg, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 215, 255), 3)
        else:
            state = "RECORDING"

    elif state == "RECORDING":
        feats = extract_two_hands_features(results)
        # Pour les signes 1, 2, 3 on exige que les 2 mains soient bien visibles
        two_hands_ok = (results.multi_hand_landmarks is not None and len(results.multi_hand_landmarks) == 2)

        if feats is not None and (target_class == 0 or two_hands_ok):
            X_data.append(feats)
            y_data.append(target_class)
            recorded_in_burst += 1

        # Barre de progression visuelle
        cv2.putText(frame, f"CAPTURE {CLASSES[target_class]} : {recorded_in_burst}/{SAMPLES_PER_BURST}",
                    (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 3)

        if recorded_in_burst >= SAMPLES_PER_BURST:
            state = "IDLE"
            print(f"[OK] {SAMPLES_PER_BURST} échantillons ajoutés pour {CLASSES[target_class]}.")

    # Affichage des compteurs en haut à gauche
    y_offset = 90
    for cid, cname in CLASSES.items():
        count = y_data.count(cid)
        cv2.putText(frame, f"[{cid}] {cname}: {count}", (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        y_offset += 30

    cv2.imshow("Entrainement Mudras (Mains Libres)", frame)

cap.release()
cv2.destroyAllWindows()
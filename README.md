# Naruto FX : reconnaissance de mudras et effets webcam

Ce projet Python utilise une webcam pour suivre des mains et un visage en temps réel, puis affiche des effets visuels inspirés de Naruto. Il contient deux expériences :

1. **Naruto FX** : un Rasengan apparaît au-dessus d'une main ouverte, un Sharingan est superposé aux yeux lorsqu'un visage est détecté, et deux Rasengan peuvent se combiner en violet.
2. **Mudras → Chidori** : un petit réseau de neurones apprend à reconnaître quatre postures de mains. Une séquence de trois mudras déverrouille ensuite l'effet Chidori.

Le projet combine **MediaPipe** (détection de points du corps), **OpenCV** (webcam, image et dessin), **scikit-learn** (classificateur), **joblib** (sauvegarde du modèle) et **pygame** (lecture audio). Il s'agit d'une démonstration interactive, pas d'un système de reconnaissance universel : les performances dépendent des exemples capturés, de la caméra et des conditions de prise de vue.

> **À retenir :** pour les mudras, le réseau ne reçoit pas les pixels de la caméra. MediaPipe transforme d'abord chaque main en coordonnées de 21 points; le classificateur apprend ensuite sur ces coordonnées. Les effets Rasengan et Sharingan, eux, sont des règles géométriques et du dessin : ils n'utilisent pas le classificateur.

## Démarrage rapide (Windows)

Les scripts ouvrent la caméra numéro `0`. Lancez les commandes depuis la **racine du dépôt**, car les chemins du modèle et des sons sont relatifs au dossier courant.

```powershell
# Installer les versions inscrites dans requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Démo Rasengan + Sharingan
.\.venv\Scripts\python.exe .\Naruto_fx.py

# Collecte d'exemples et entraînement des mudras
.\.venv\Scripts\python.exe .\Mudras\1_mudras_training.py

# Reconnaissance des mudras et déverrouillage du Chidori
.\.venv\Scripts\python.exe .\Mudras\2_chidori_justu.py

# (Ré)générer les fichiers audio WAV
.\.venv\Scripts\python.exe .\generate_sfx.py
```

Le dépôt contient déjà `mudra_model.pkl`, mais le script d'inférence s'attend à le trouver dans le dossier courant. Si vous modifiez les données d'entraînement, relancez le programme d'entraînement et appuyez sur `T` pour produire un nouveau modèle.

## Parcours des deux expériences

### Naruto FX

`Naruto_fx.py` lit chaque image de la caméra et la retourne horizontalement pour obtenir un aperçu miroir. MediaPipe cherche simultanément un visage et jusqu'à deux mains.

- **Visage trouvé** : le script construit une texture Sharingan, la limite à la zone des yeux, puis dessine le maillage du visage. Un son est joué à l'apparition du visage.
- **Main ouverte** : si le bout du majeur est plus haut dans l'image que sa base, un Rasengan est dessiné près de la paume. La main droite donne le bleu, la gauche le rouge.
- **Deux auriculaires proches** : lorsque les deux mains sont visibles et que la distance entre leurs auriculaires est inférieure à `1.2` fois une taille de paume de référence, les Rasengan deviennent violets.
- **Audio** : le son du Rasengan boucle tant qu'une main est ouverte, puis s'estompe quand elle se referme. Les sons manquants sont signalés et l'effet concerné reste silencieux.

Les effets sont générés avec des formes OpenCV, des couches transparentes, du flou lumineux et des variations aléatoires. Il n'y a pas de modèle entraîné pour reconnaître les yeux ou décider qu'une main est ouverte.

### Mudras et Chidori

Le parcours se déroule en deux programmes :

1. `Mudras/1_mudras_training.py` recueille des exemples depuis la webcam, entraîne un `MLPClassifier` scikit-learn et enregistre le classificateur.
2. `Mudras/2_chidori_justu.py` recharge ce classificateur, classe chaque image et vérifie que la séquence **BOEUF → LIEVRE → SINGE** a été tenue assez longtemps. Après cette séquence, ouvrir la main gauche déclenche le Chidori.

La détection des mains de MediaPipe et l'apprentissage scikit-learn sont deux opérations différentes : MediaPipe fournit les points; le MLP apprend à associer leur géométrie à une étiquette. Le guide [`Mudras/README.md`](Mudras/README.md) détaille les coordonnées, le réseau, la capture, le calcul du score et les limites importantes.

## Commandes du programme d'entraînement

Dans la fenêtre de capture :

| Touche | Action |
|---|---|
| `0` | Capturer la classe `NEUTRE` |
| `1` | Capturer `BOEUF` |
| `2` | Capturer `LIEVRE` |
| `3` | Capturer `SINGE` |
| `T` | Entraîner et sauvegarder le modèle |
| `R` | Effacer les exemples capturés en mémoire |
| `Q` | Quitter |

Chaque touche de classe ouvre un compte à rebours de trois secondes, puis le programme essaie d'ajouter 100 images valides à cette classe. `NEUTRE` accepte au moins une main; les trois autres classes exigent deux mains détectées. Les exemples et leurs étiquettes restent en mémoire jusqu'à la fin du programme : ils ne constituent pas un jeu de données sauvegardé. `R` efface ces exemples en mémoire, mais ne supprime pas le fichier `mudra_model.pkl` déjà présent.

Pour une reconnaissance cohérente, capturer les **quatre classes** est recommandé. Variez légèrement la position et l'orientation des mains, tout en gardant un éclairage et un cadrage raisonnables. Les 100 images consécutives d'une seule capture se ressemblent beaucoup; plusieurs captures dans des conditions légèrement différentes donnent une représentation plus utile.

## Ce que signifient les résultats affichés

- À l'entraînement, le message « Précision » est calculé par `clf.score(X_test, y_test)`. Pour un `MLPClassifier`, ce score est le **taux de prédictions correctes (accuracy)** sur une partie des exemples mise de côté, et non une mesure de précision au sens précision/rappel.
- En inférence, le HUD affiche le nom du mudra seulement si la probabilité la plus élevée est au moins `0.95`. Sinon, le nom reste `NEUTRE`.
- Lorsque MediaPipe ne détecte aucune main, le classificateur n'est pas appelé et le script conserve également l'étiquette par défaut `NEUTRE`. Cette situation n'est donc pas une classe « aucune main » apprise séparément.
- Le dépôt contient des captures d'écran et des vidéos de démonstration. Elles illustrent des sorties possibles, mais ne prouvent pas une précision générale ni un résultat de benchmark. Le nombre d'accuracy obtenu dépend de l'entraînement effectué sur la machine.

## Fichiers du projet

| Fichier ou dossier | Rôle |
|---|---|
| [`Naruto_fx.py`](Naruto_fx.py) | Boucle webcam pour le Sharingan, le maillage facial, les Rasengan, la fusion des deux effets et leurs sons. Fonctions principales : `create_sharingan_texture`, `apply_sharingan`, `draw_lightning_arc` et `draw_rasengan`. |
| [`Mudras/1_mudras_training.py`](Mudras/1_mudras_training.py) | Capture les exemples et entraîne le MLP. Sa fonction de traitement principale est `extract_two_hands_features`. Le reste du script initialise MediaPipe/OpenCV puis gère la capture et l'entraînement dans une boucle. |
| [`Mudras/2_chidori_justu.py`](Mudras/2_chidori_justu.py) | Charge le modèle, prédit le mudra et gère le combo Chidori. Fonctions/classes principales : `extract_two_hands_features`, `JutsuComboTracker`, `draw_lightning_bolt` et `draw_chidori`. |
| [`generate_sfx.py`](generate_sfx.py) | Fabrique les trois effets sonores avec NumPy puis les écrit en WAV PCM mono 16 bits. Fonctions : `save_wav`, `synth_sharingan`, `synth_rasengan` et `synth_chidori`. |
| [`mudra_model.pkl`](mudra_model.pkl) | Modèle scikit-learn sérialisé par joblib, avec le dictionnaire des classes. Ce fichier binaire n'est pas le jeu d'exemples d'entraînement. |
| [`requirements.txt`](requirements.txt) | Versions figées des paquets Python installés, y compris les dépendances transitives de l'environnement. |
| [`Assets/Images/`](Assets/Images/) | Schéma des points de la main, exemples des mudras et images des effets produits. |
| [`Assets/Sounds/`](Assets/Sounds/) | Fichiers WAV consommés par les deux démonstrations webcam. |
| [`Assets/Videos/`](Assets/Videos/) | Enregistrements de démonstration des deux expériences. |
| [`.gitignore`](.gitignore) | Exclut `.venv` et `.vscode` du suivi Git. |
| `.vscode/settings.json` | Réglage local de VS Code indiquant le gestionnaire d'environnements virtuels; ce fichier n'est pas suivi par Git dans l'état inspecté. |

Les fonctions principales et le comportement de chaque fichier sont expliqués dans les sections ci-dessus et dans le guide des mudras. Les scripts de webcam s'exécutent au lancement du fichier (ils n'ont pas de fonction `main()` séparée); importer ces scripts depuis un autre programme peut donc ouvrir la caméra et démarrer leur boucle.

### Inventaire des ressources dans `Assets/`

| Fichier | Contenu / rôle |
|---|---|
| `Images/20_hand_landmarks.jpg` | Schéma numéroté des 21 repères d'une main. |
| `Images/hox_mudra.jpg` | Capture d'exemple où le HUD affiche BOEUF et la progression du combo. |
| `Images/Hare_mudra.jpg` | Capture d'exemple où le HUD affiche LIEVRE. |
| `Images/monkey_mudra.jpg` | Capture où SINGE est reconnu et le combo est déverrouillé. |
| `Images/Chidori_unlocked.png` | Exemple de l'effet Chidori dessiné sur la webcam. |
| `Images/Charingan.jpg` | Exemple du maillage facial et des Sharingan superposés aux yeux. Le nom de fichier est conservé tel quel. |
| `Images/Naruto FX - Rasengan - Blue  and Red (1).jpg` | Exemple des Rasengan bleu et rouge (une main de chaque côté). |
| `Images/Naruto FX - Rasengan - Purple.jpg` | Exemple du rendu violet lorsque les auriculaires sont rapprochés. |
| `Sounds/Chidori.wav` | Son de l'effet Chidori, chargé par le script du combo. |
| `Sounds/rasengan.wav` | Son bouclé pendant l'activation d'un Rasengan. |
| `Sounds/sharingan.wav` | Son joué lorsqu'un visage apparaît dans la démo Naruto FX. |
| `Videos/Chidori_Combo_System15122026.mp4` | Enregistrement de démonstration du combo Chidori. |
| `Videos/Naruto FX - Rasengan Electrique & Sharingan 2026-12-15 07-51-20.mp4` | Enregistrement de démonstration Rasengan et Sharingan. |

## Illustrations des résultats

### Mudras et Chidori

Le schéma fourni montre les 21 repères utilisés pour une main; les images suivantes illustrent des étapes de la séquence et l'effet déverrouillé.

![Les 21 repères d'une main](Assets/Images/20_hand_landmarks.jpg)

![Étape BOEUF reconnue dans le HUD](Assets/Images/hox_mudra.jpg)

![Étape LIEVRE reconnue dans le HUD](Assets/Images/Hare_mudra.jpg)

![SINGE reconnu et Chidori déverrouillé](Assets/Images/monkey_mudra.jpg)

![Effet Chidori affiché après le déverrouillage](Assets/Images/Chidori_unlocked.png)

### Sharingan et Rasengan

![Sharingan et maillage facial](Assets/Images/Charingan.jpg)

![Rasengan bleu et rouge](<Assets/Images/Naruto FX - Rasengan - Blue  and Red (1).jpg>)

![Rasengan violet lorsque les auriculaires se rapprochent](<Assets/Images/Naruto FX - Rasengan - Purple.jpg>)

## Limites et détails pratiques

- Les scripts utilisent `cv2.VideoCapture(0)` : la caméra numéro `0` doit exister et être accessible.
- L'usage des chemins relatifs implique de lancer les commandes depuis la racine du dépôt.
- Le script de combo affiche dans son message de démarrage qu'il faut ouvrir la main droite, mais son HUD et la condition réelle attendent la **main gauche**.
- Le message d'erreur du script de combo nomme un ancien fichier d'entraînement (`1_train_mudras.py`); le fichier présent dans ce dépôt est `Mudras/1_mudras_training.py`.
- Le script d'entraînement ne teste que la présence d'au moins deux classes avant l'appel à `train_test_split`. Avec une classe ne contenant qu'un seul exemple, la séparation stratifiée peut échouer. Capturer suffisamment d'exemples de chaque classe avant `T`.
- Le script de prédiction associe l'indice de la colonne de `predict_proba` directement à `CLASSES`. Cela convient lorsque les classes apprises sont présentes et contiguës à partir de `0`; avec des étiquettes manquantes au milieu, l'association peut être fausse. Entraîner les quatre classes `0` à `3` évite ce cas dans l'utilisation normale.
- Les fichiers `.pkl`/joblib sont des objets Python sérialisés. Ne chargez que des fichiers de modèle provenant d'une source de confiance.


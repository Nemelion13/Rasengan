# Guide détaillé : apprentissage et reconnaissance des mudras

Ce guide décrit le fonctionnement réel des deux scripts du dossier `Mudras/`. Il suppose peu de connaissances en apprentissage automatique; les termes techniques sont introduits progressivement.

## L'idée générale

Une caméra fournit des images. Le programme ne donne pas ces images directement au classificateur. À la place :

1. **MediaPipe Hands** repère jusqu'à deux mains dans l'image et estime 21 points pour chacune.
2. `extract_two_hands_features` transforme ces points en un tableau de 126 nombres.
3. Pendant la collecte, chaque tableau reçoit une étiquette choisie par la touche (`0`, `1`, `2` ou `3`).
4. scikit-learn ajuste un `MLPClassifier` à partir des tableaux et étiquettes.
5. Pendant la démo, le même calcul de 126 nombres est appliqué à chaque image, et le classificateur estime la classe la plus probable.
6. Un second composant, qui n'est **pas** le réseau de neurones, vérifie dans le temps l'ordre BOEUF → LIEVRE → SINGE et déclenche les effets Chidori.

On peut voir MediaPipe comme un outil qui traduit l'image en « squelette de main », puis le MLP comme un outil qui apprend à donner un nom à ce squelette.

## Quelles classes sont apprises ?

Le dictionnaire de `1_mudras_training.py` associe des entiers à des noms :

| Étiquette enregistrée | Nom affiché |
|---:|---|
| `0` | `NEUTRE` |
| `1` | `BOEUF` |
| `2` | `LIEVRE` |
| `3` | `SINGE` |

Ces noms n'ont pas de signification intégrée pour scikit-learn. Le programme apprend uniquement que « ces exemples ont reçu l'étiquette 0 », « ceux-là l'étiquette 1 », etc. C'est l'utilisateur qui fournit la réponse attendue en appuyant sur la touche correspondante.

`NEUTRE` est une posture annotée comme les autres; elle n'est pas synonyme, dans le modèle, d'absence de main. Le code de capture autorise cependant une ou deux mains pour cette classe, alors que les classes `BOEUF`, `LIEVRE` et `SINGE` ne sont ajoutées que si MediaPipe voit exactement deux mains.

## Les 21 points de chaque main

MediaPipe Hands renvoie 21 repères ordonnés : poignet, articulations et extrémités des doigts. L'image [`20_hand_landmarks.jpg`](../Assets/Images/20_hand_landmarks.jpg) représente leur numérotation. Les points sont fournis dans l'objet `multi_hand_landmarks`; le script ne sauvegarde pas cette image ni les pixels qui l'entourent.

Pour chaque repère, le script prend trois valeurs :

- `x` : position horizontale normalisée par rapport à la largeur de l'image;
- `y` : position verticale normalisée par rapport à la hauteur de l'image;
- `z` : estimation relative de profondeur de MediaPipe. Ce n'est pas une distance mesurée en centimètres.

Une main donne donc `21 × 3 = 63` valeurs. Deux emplacements de main sont toujours préparés, ce qui donne `2 × 63 = 126` caractéristiques par image.

### Normalisation calculée par le code

La fonction `extract_two_hands_features` présente dans les deux scripts suit ces étapes :

1. Elle renvoie `None` si aucune main n'a de repères.
2. Elle trie les mains selon la coordonnée horizontale `x` du poignet (`landmark[0]`). Le premier emplacement correspond ainsi à la main la plus à gauche dans l'image retournée, et non à une identité anatomique gauche/droite.
3. Si deux mains sont visibles, elle calcule comme origine la moyenne des coordonnées `(x, y, z)` de leurs poignets. Si une seule main est visible, son poignet est l'origine.
4. Elle mesure une taille de référence sur la première main triée : la distance euclidienne entre le poignet `0` et la base du majeur `9`, en trois dimensions, à laquelle elle ajoute `0.000001` pour éviter une division par zéro.
5. Pour chacun des 21 points de chaque emplacement, elle ajoute les trois coordonnées transformées :

   ```text
   x_normalise = (x_du_point - x_de_reference) / taille_de_reference
   y_normalise = (y_du_point - y_de_reference) / taille_de_reference
   z_normalise = (z_du_point - z_de_reference) / taille_de_reference
   ```

6. Si une seule main est visible, les 63 valeurs du deuxième emplacement sont des zéros.
7. Le résultat est converti en tableau `numpy.float32`. À l'entraînement il a la forme `(126,)`; pour prédire un seul exemple, le script d'inférence le remodèle en `(1, 126)` (une ligne, 126 colonnes).

La soustraction retire une grande partie de l'effet de position dans l'image; la division réduit l'effet de taille apparente. La représentation conserve surtout la géométrie relative des doigts et de la paume. Ce n'est pas une invariance parfaite : angle, occlusion, erreurs de détection, miroir et qualité de caméra peuvent toujours changer les nombres.

### Ce qui est conservé — et ce qui ne l'est pas

Pendant une session d'entraînement :

- `X_data` contient les vecteurs de 126 nombres;
- `y_data` contient, dans le même ordre, les étiquettes entières;
- chaque frame valide est un nouvel exemple. Le code ne choisit pas une seule image représentative par geste.

Ces listes restent en mémoire vive. Le script ne les écrit ni en CSV, ni en base de données, ni dans le fichier du modèle. En quittant le programme, elles sont perdues. Le fichier `mudra_model.pkl` reçoit uniquement un dictionnaire de deux éléments : le classificateur entraîné (`"model"`) et le dictionnaire des noms de classe (`"classes"`).

Le modèle sérialisé contient les paramètres appris du réseau (poids et biais, ainsi que l'information de classes de scikit-learn); il ne contient pas une archive des images de webcam ni la liste des 126 valeurs de tous les exemples. Le score de test est affiché dans le terminal, mais n'est pas ajouté à ce dictionnaire.

## Comment la collecte fonctionne

`1_mudras_training.py` initialise MediaPipe Hands avec un maximum de deux mains, puis ouvre la caméra `0`. Pour chaque frame, il la retourne horizontalement, la convertit de BGR en RGB pour MediaPipe, détecte les repères et les dessine sur l'aperçu.

Le programme suit trois états :

- `IDLE` : attend une touche de classe, `T`, `R` ou `Q`;
- `COUNTDOWN` : attend trois secondes pour laisser le temps de faire la posture;
- `RECORDING` : essaie d'ajouter 100 caractéristiques valides à la classe choisie.

Une capture interrompue par une image où les mains ne sont pas détectées n'ajoute pas d'exemple pour cette image. Pour `BOEUF`, `LIEVRE` et `SINGE`, le code exige exactement deux mains; il continue la capture jusqu'à atteindre 100 exemples valides. `NEUTRE` a une règle plus permissive, car elle accepte un vecteur construit avec une main.

Les nombres affichés à l'écran sont les comptes d'exemples déjà présents dans `y_data`, pas une mesure de qualité. Plusieurs rafales par classe sont possibles. Les frames consécutives étant très similaires, 100 frames d'une seule posture apportent moins de diversité que plusieurs captures variées.

## Ce que fait scikit-learn pendant l'entraînement

### Séparation entraînement / test

Lorsque `T` est pressée, le script refuse de continuer si moins de deux classes sont présentes. Sinon, il convertit les listes en tableaux NumPy et appelle :

```python
train_test_split(
    X_arr, y_arr,
    test_size=0.2,
    random_state=42,
    stratify=y_arr
)
```

- `test_size=0.2` met 20 % des exemples de côté pour le test et laisse 80 % pour l'apprentissage.
- `stratify=y_arr` tente de conserver les proportions de classes dans les deux groupes.
- `random_state=42` rend la séparation reproductible pour le même jeu de données.

Le réseau est ajusté uniquement sur `X_train` et `y_train`. Le code calcule ensuite `clf.score(X_test, y_test)`.

**Important :** ce score est une accuracy, c'est-à-dire la fraction des étiquettes test correctement prédites. Par exemple, `0.90` correspond à 90 % de prédictions exactes sur ce sous-ensemble. Ce n'est pas la preuve que 90 % de tous les mudras possibles seront reconnus. Le jeu de test provient de la même session de collecte et des frames proches peuvent se retrouver dans les deux groupes; le résultat peut donc être optimiste par rapport à de nouvelles personnes ou conditions.

Le code ne calcule pas de matrice de confusion, de précision/rappel par classe, de validation croisée, et ne sauvegarde pas ce score. Une classe avec trop peu d'exemples peut faire échouer la séparation stratifiée, même si deux classes ou plus sont présentes.

### Architecture du réseau de neurones

La ligne utilisée est :

```python
MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
```

`MLPClassifier` signifie *Multi-Layer Perceptron Classifier*. C'est un réseau entièrement connecté : chaque neurone d'une couche reçoit les sorties de tous les neurones de la couche précédente. Il ne s'agit pas d'un réseau convolutif qui lit directement l'image, ni d'un réseau récurrent qui mémorise les frames précédentes.

Avec les quatre classes présentes, les couches sont :

```text
126 valeurs d'entrée → 128 neurones → 64 neurones → 4 sorties de classe
```

Les deux couches cachées utilisent l'activation ReLU par défaut de scikit-learn; le solveur par défaut est Adam. Les détails laissés par défaut par le script (dont activation et solveur) viennent de `MLPClassifier`.

Dans une couche cachée, chaque neurone calcule une somme pondérée de ses entrées et ajoute un biais : `z = somme(poids × entrées) + biais`. ReLU conserve les valeurs positives (`max(0, z)`) et met les valeurs négatives à zéro. Les sorties de cette couche deviennent les entrées de la suivante. Les poids indiquent l'influence de chaque valeur; le biais déplace le seuil d'activation. Au départ, ces paramètres sont initialisés, puis l'entraînement les ajuste.

La dernière couche produit un score par classe. Pour les quatre classes, elle transforme ces scores en probabilités avec softmax : `p(classe k) = exp(score k) / somme(exp(score de toutes les classes))`. Ces probabilités totalisent 1. Le programme retient celle qui est la plus élevée; la règle du seuil `0.95` est appliquée ensuite par le script d'inférence.

Pour rendre l'ordre de grandeur concret, avec quatre classes le réseau a :

```text
(126 + 1) × 128 + (128 + 1) × 64 + (64 + 1) × 4
= 24 772 paramètres (poids et biais)
```

Le `+1` dans chaque terme représente le biais de chaque neurone de la couche visée. Si moins de quatre classes sont présentes dans les données, la couche de sortie et le nombre de paramètres dépendent des classes effectivement apprises.

Pendant `fit`, le réseau :

1. calcule une prédiction à partir des 126 valeurs;
2. compare la sortie à l'étiquette fournie;
3. mesure l'erreur de classification avec la perte logarithmique : une prédiction qui attribue une faible probabilité à la bonne classe coûte davantage;
4. propage l'information de l'erreur vers les couches précédentes (*rétropropagation*);
5. ajuste les poids et biais avec Adam pour réduire cette erreur;
6. répète ce processus, avec au plus 500 itérations configurées par `max_iter`.

Ainsi, « apprendre BOEUF » ne signifie pas mémoriser le nom du signe dans une règle codée à la main. Le réseau ajuste ses paramètres pour que des vecteurs similaires aux exemples étiquetés BOEUF produisent une sortie plus favorable à cette classe. Il n'apprend pas directement le mouvement ni la sémantique du mudra : il classe une configuration de points par image.

## Comment la prédiction devient un Chidori

`2_chidori_justu.py` charge le dictionnaire produit par joblib. Il appelle la même extraction de 126 valeurs à chaque frame, calcule `predict_proba`, puis prend la plus grande probabilité. Si elle est inférieure à `CONFIDENCE_THRESHOLD = 0.95`, l'étiquette affichée reste `NEUTRE`. Une probabilité élevée est un score du modèle, pas une garantie que la réponse soit correcte.

Le suivi de la séquence est une logique distincte du MLP :

- `JutsuComboTracker` attend `BOEUF`, puis `LIEVRE`, puis `SINGE`;
- chaque signe attendu doit être reconnu de façon continue au moins `0.25` seconde;
- une fois une étape validée, la suivante doit arriver avant le délai de `3.5` secondes, sinon le suivi revient au début;
- une fois la séquence terminée, le combo reste déverrouillé jusqu'à sa réinitialisation;
- quand la main gauche est ouverte après déverrouillage, `draw_chidori` dessine une sphère et des éclairs; l'audio correspondant boucle puis s'estompe à la fermeture de la main.

L'ouverture est déterminée par une comparaison géométrique simple : la coordonnée verticale du bout du majeur (`landmark[12]`) doit être au-dessus de celle de sa base (`landmark[9]`) dans l'image. Le code ne reconnaît donc pas la paume ouverte en analysant l'apparence complète des doigts.

## Fonctions et responsabilités des deux fichiers

### `1_mudras_training.py`

- `extract_two_hands_features(hand_results)` : convertit les repères MediaPipe en vecteur normalisé de 126 nombres, ou renvoie `None`.
- Le code de niveau module initialise les classes, MediaPipe et la webcam; il n'est pas protégé par `if __name__ == "__main__"`.
- La boucle de capture gère le compte à rebours, les rafales, les compteurs visuels, les raccourcis et l'entraînement.
- Lors de `T`, `MLPClassifier` est ajusté puis `joblib.dump({"model": clf, "classes": CLASSES}, MODEL_PATH)` écrit le fichier de modèle.

### `2_chidori_justu.py`

- `extract_two_hands_features(hand_results)` : reprend volontairement la même extraction pour que le format d'entrée soit celui utilisé pendant l'entraînement.
- `JutsuComboTracker.__init__` : initialise la séquence attendue, les délais et l'état courant.
- `JutsuComboTracker.update(detected_sign)` : valide la tenue d'un signe, passe à l'étape suivante ou expire le combo.
- `JutsuComboTracker.reset()` : remet le combo à zéro.
- `draw_lightning_bolt(...)` : trace un éclair segmenté avec un halo et un cœur blanc.
- `draw_chidori(...)` : dessine le noyau lumineux puis plusieurs décharges aléatoires autour.
- La boucle de niveau module effectue les prédictions, dessine le HUD, traite la main gauche et gère l'audio et l'affichage.

Les deux fichiers du dossier s'exécutent immédiatement lorsqu'ils sont lancés; ils ne fournissent pas une API de fonctions sûre à importer sans démarrer la webcam.

## Exemples visuels du dépôt

Les images ci-dessous sont des exemples présents dans le dépôt. Elles montrent le HUD pendant la séquence et l'effet après son déverrouillage; elles ne constituent pas un rapport de test statistique.

![Référence visuelle des 21 points MediaPipe](../Assets/Images/20_hand_landmarks.jpg)

![Exemple de reconnaissance de BOEUF](../Assets/Images/hox_mudra.jpg)

![Exemple de reconnaissance de LIEVRE](../Assets/Images/Hare_mudra.jpg)

![SINGE détecté et combo déverrouillé](../Assets/Images/monkey_mudra.jpg)

![Exemple de l'effet Chidori](../Assets/Images/Chidori_unlocked.png)

## Limites et points d'attention

1. **Capturer les quatre classes.** Le classificateur apprend seulement les étiquettes effectivement présentes. La démo prend l'indice maximal de `predict_proba` et l'utilise comme clé de `CLASSES`. Les colonnes de probabilités suivent `clf.classes_`; si une étiquette intermédiaire manque, cet indice n'est plus nécessairement l'étiquette correspondante. Une collecte des classes `0`, `1`, `2` et `3` évite ce décalage dans le scénario prévu.
2. **Plusieurs exemples par classe.** Le code vérifie seulement qu'au moins deux classes sont présentes; cela ne garantit pas que la séparation stratifiée soit possible. Il faut assez d'exemples dans chaque classe utilisée.
3. **Pas de sauvegarde du jeu d'entraînement.** Si l'on veut comparer les entraînements ou reconstruire un modèle identique, il faudrait conserver séparément les données, les conditions de capture et les versions logicielles. Ce n'est pas fait par les scripts actuels.
4. **Dépendance à la vue.** Le tri gauche/droite est basé sur la position dans l'image retournée; la normalisation aide face au déplacement et à la taille, mais les angles, rotations et occultations restent importants.
5. **`NEUTRE` ambigu.** Une prédiction sans confiance suffisante et une absence de mains affichent toutes deux `NEUTRE`, mais seule une posture capturée avec la touche `0` est un exemple annoté de cette classe.
6. **Indice versus étiquette dans l'inférence.** Comme indiqué ci-dessus, le mapping actuel suppose des classes apprises contiguës à partir de zéro; ne pas omettre une classe intermédiaire.
7. **Message de main incohérent.** Le message de démarrage parle d'ouvrir la main droite, alors que le HUD et la condition de détection du Chidori utilisent la main gauche.
8. **Chemins relatifs.** `mudra_model.pkl` est recherché depuis le dossier courant. Exécuter le script depuis la racine du dépôt évite de chercher le fichier au mauvais endroit.
9. **Chargement du modèle.** Les fichiers joblib sont sérialisés comme des objets Python; charger un modèle inconnu peut exécuter du code. Utiliser uniquement un fichier de confiance.


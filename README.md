# Détection et segmentation du pneumothorax sur radiographies thoraciques

Projet du **Défi 3** (Master IDS) : à partir de 9 712 radiographies thoraciques au format DICOM, prédire

1. **Question 1 (classification)** : la radio présente-t-elle un pneumothorax (1) ou non (0) ? Critère : exactitude, puis valeur prédictive positive (VPP) en cas d'égalité.
2. **Question 2 (segmentation)** : où se situe le pneumothorax ? Le masque est rendu en RLE. Critère : coefficient de Dice moyen par image (Dice = 1 si le masque prédit et le masque réel sont vides).

Les données (images et fichiers de labels) sont fournies par l'enseignant et ne sont **pas** publiées ici.

![Exemples de masques prédits (contour jaune) sur des radios du fichier de test](images/exemples_predictions.png)

*Exemples de masques prédits (contour jaune) sur des radiographies du fichier de test, issus du notebook de segmentation.*

## Résultats

Mesurés sur 1 456 images de validation (patients distincts de l'entraînement), à la résolution 256×256. Référence « tout négatif » (répondre toujours « pas de pneumothorax ») : **0,781** en exactitude comme en Dice.

| Modèle | Dice moyen (réglages optimisés) | Exactitude (seuil 0,4) |
|---|---|---|
| A | 0,8299 | 0,876 |
| B (30 époques) | 0,8278 | 0,877 |
| C | 0,8280 | 0,884 |
| **Ensemble A+B+C** | **0,8328** | **0,884** |

![Comparaison des modèles](images/comparaison_modeles.png)

Les écarts entre modèles sont de quelques millièmes. L'ensemble apporte un gain régulier en Dice (+0,003 à +0,005), mais pas en exactitude par rapport au meilleur modèle seul. Les seuils ont été choisis sur la même validation que celle qui sert à annoncer le score : les chiffres sont donc très légèrement optimistes.

![Courbes d'apprentissage](images/courbes_apprentissage.png)

L'entraînement de 30 époques ne fait pas mieux que celui de 12 : la perte d'entraînement continue de baisser alors que la validation stagne (surapprentissage).

## Méthode

- **Prétraitement** : lecture DICOM (`pydicom`), correction de la polarité MONOCHROME1, normalisation min-max par image, réduction à 256×256.
- **Labels** : décodage du RLE du fichier d'entraînement (décalages relatifs, parcours par colonnes, convention Kaggle SIIM), fusion des masques multiples d'une même image.
- **Séparation entraînement / validation** par patient (`StratifiedGroupKFold`) : aucun patient n'est présent des deux côtés.
- **Modèle** : U-Net avec encodeur ResNet34 pré-entraîné (`segmentation-models-pytorch`), à deux sorties : un masque et une probabilité de pneumothorax. Perte = BCE + Dice (masque) + 0,5 × BCE (classe).
- **Prédiction** : moyenne de 3 modèles et de l'image retournée (test-time augmentation). Le masque est calculé à 256×256, puis remonté à la taille d'origine avant l'encodage RLE.
- **Réglages de décision** (seuil de classe, seuil de pixel, surface minimale) choisis sur la validation.

![Exactitude et VPP selon le seuil](images/seuil_classifieur.png)

## Contenu du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/1_Classification_pneumothorax.ipynb` | Question 1 : description des données, modèle, choix du seuil, prédictions |
| `notebooks/2_Segmentation_pneumothorax.ipynb` | Question 2 : description des masques, modèle, réglage des seuils, prédictions RLE |
| `scripts/predict_pneumothorax.py` | Script de rendu, question 1 : dossier de DICOM -> CSV `IdImage, Pneumothorax` |
| `scripts/predict_masks.py` | Script de rendu, question 2 : dossier de DICOM -> CSV `IdImage, Mask` (RLE) |
| `rapport/Rapport_defi3_pneumothorax.docx` | Rapport détaillé, cellule par cellule |
| `images/` | Figures utilisées dans ce document |

## Utilisation

```bash
pip install pydicom segmentation-models-pytorch opencv-python pandas

# Question 1
python scripts/predict_pneumothorax.py --input DOSSIER_DICOM --output pneumothorax.csv

# Question 2 (--three-columns ajoute la colonne Pneumothorax)
python scripts/predict_masks.py --input DOSSIER_DICOM --output masques.csv --three-columns
```

Les scripts cherchent les poids `model_*.pt` **à côté d'eux** (ou avec `--weights fichier1.pt fichier2.pt`). Les poids ne sont pas versionnés (environ 94 Mo chacun) : pour les régénérer, ouvrir un notebook dans Google Colab (GPU), placer les données sur Drive et mettre `TRAIN = True` dans la partie 0 (environ 11 minutes par modèle sur un GPU T4).

Seuils par défaut : `predict_pneumothorax.py` classe 0,4 ; `predict_masks.py` classe 0,3, pixel 0,2, surface minimale 400 (modifiables avec `--thr-class`, `--thr-pixel`, `--min-area`).

Les scripts ont été vérifiés contre le notebook sur 50 images : labels identiques à 100 % et Dice moyen de 1,0 entre masques.

## Limites et pistes

- Une seule résolution testée (256×256). Le 512×512 devrait aider sur les petits pneumothorax, qui sont les plus difficiles à segmenter, au prix d'un calcul environ quatre fois plus long.
- Un seul découpage entraînement / validation : une validation croisée donnerait une mesure plus stable.
- Une seule architecture : comparer d'autres encodeurs ou d'autres réseaux de segmentation.
- 906 des 993 images du fichier de test étaient disponibles ; les prédictions couvrent ces 906 images.

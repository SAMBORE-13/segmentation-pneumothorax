#!/usr/bin/env python3
"""Script 2 - Segmentation : masque du pneumothorax encode en RLE.

Usage :
    python predict_masks.py --input DOSSIER_DICOM --output masques.csv
    python predict_masks.py --input DOSSIER_DICOM --weights model_A.pt model_B.pt --output predictions.csv --three-columns

Entree : un dossier contenant des fichiers .dcm (les sous-dossiers sont parcourus).
Sortie : un CSV avec les colonnes IdImage, Mask (RLE), ou IdImage, Pneumothorax, Mask
         avec l'option --three-columns.

Format RLE (identique au fichier d'entrainement train_rle.csv) :
  - pixels parcourus colonne par colonne, sur la taille d'origine de l'image (1024 x 1024),
  - paires "decalage longueur", le decalage etant compte depuis la fin du bloc precedent,
  - "-1" quand aucun pneumothorax n'est predit,
  - une seule ligne par image : le RLE couvre l'ensemble de la zone predite.

Modele : U-Net (encodeur ResNet34) avec une tete de classification. Si plusieurs fichiers de
poids sont fournis, les probabilites des modeles sont moyennees (ensemble).
Sans --weights, le script utilise tous les fichiers model_*.pt places a cote de lui
(a defaut, unet_r34_best.pt).

Dependances : numpy, pandas, opencv-python, pydicom, torch, segmentation-models-pytorch
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

SIZE = 256                 # resolution d'entree du modele
DEFAULT_THR_CLASS = 0.3    # un masque n'est produit que si la probabilite de classe depasse ce seuil
DEFAULT_THR_PIXEL = 0.2    # seuil de binarisation des pixels
DEFAULT_MIN_AREA = 400     # surface minimale (pixels a 256x256) ; en dessous, masque vide
# Les trois seuils ont ete choisis sur le jeu de validation.
HERE = os.path.dirname(os.path.abspath(__file__))


def load_image(path):
    """Lit un DICOM : renvoie l'image 256x256 (uint8) et sa taille d'origine (lignes, colonnes)."""
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        img = img.max() - img                      # inversion des polarites
    shape = (int(ds.Rows), int(ds.Columns))
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    return (img * 255).astype(np.uint8), shape


def rle_encode(mask):
    """Masque binaire (lignes x colonnes) -> chaine RLE ('-1' si vide)."""
    p = mask.T.flatten().astype(np.int8)           # ordre colonnes
    d = np.diff(np.concatenate(([0], p, [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    if len(starts) == 0:
        return "-1"
    offsets = starts - np.concatenate(([0], ends[:-1]))
    return " ".join(f"{o} {l}" for o, l in zip(offsets, ends - starts))


def find_weights(paths):
    """Fichiers de poids : ceux donnes en option, sinon model_*.pt a cote du script."""
    if paths:
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            sys.exit(f"Fichier(s) de poids introuvable(s) : {missing}")
        return paths
    found = sorted(glob.glob(os.path.join(HERE, "model_*.pt")))
    legacy = os.path.join(HERE, "unet_r34_best.pt")
    if not found and os.path.isfile(legacy):
        found = [legacy]
    if not found:
        sys.exit("Aucun fichier de poids : placez model_*.pt a cote du script ou utilisez --weights.")
    return found


def build_model(weights, device):
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=1, classes=1,
                     aux_params=dict(classes=1, dropout=0.2))
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.to(device).eval()


def run_models(models, x, device):
    """Probabilites (masque, classe), moyennees sur les modeles et sur le flip horizontal."""
    p_sum, c_sum = 0, 0
    with torch.no_grad():
        for m in models:
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                mo, co = m(x)
                mo2, co2 = m(x.flip(-1))
            p_sum = p_sum + (torch.sigmoid(mo.float()) + torch.sigmoid(mo2.float()).flip(-1)) / 2
            c_sum = c_sum + (torch.sigmoid(co.float()) + torch.sigmoid(co2.float())) / 2
    n = len(models)
    return (p_sum / n)[:, 0], (c_sum / n)[:, 0]


def image_id(path):
    return os.path.splitext(os.path.basename(path))[0]


def main():
    ap = argparse.ArgumentParser(description="Segmentation du pneumothorax (RLE) a partir de DICOM.")
    ap.add_argument("--input", required=True, help="dossier contenant les fichiers .dcm")
    ap.add_argument("--weights", nargs="+", default=None, help="un ou plusieurs fichiers de poids")
    ap.add_argument("--output", default="masques.csv", help="CSV de sortie")
    ap.add_argument("--three-columns", action="store_true",
                    help="ajoute la colonne Pneumothorax (IdImage, Pneumothorax, Mask)")
    ap.add_argument("--thr-class", type=float, default=DEFAULT_THR_CLASS, help="seuil du classifieur")
    ap.add_argument("--thr-pixel", type=float, default=DEFAULT_THR_PIXEL, help="seuil des pixels")
    ap.add_argument("--min-area", type=int, default=DEFAULT_MIN_AREA, help="surface minimale (256x256)")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.input, "**", "*.dcm"), recursive=True))
    if not files:
        sys.exit(f"Aucun fichier .dcm trouve dans {args.input}")

    weights = find_weights(args.weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [build_model(w, device) for w in weights]
    print(f"{len(files)} images | {len(models)} modele(s) | appareil : {device}")

    results = {}                                    # id -> (pneumothorax 1/0, rle)
    for s in range(0, len(files), args.batch_size):
        imgs, shapes, ids = [], [], []
        for f in files[s:s + args.batch_size]:
            try:
                img, shape = load_image(f)
                imgs.append(img); shapes.append(shape); ids.append(image_id(f))
            except Exception as e:                  # image illisible : on le signale
                print(f"ATTENTION : {f} illisible ({e}) -> masque vide", file=sys.stderr)
                results[image_id(f)] = (0, "-1")
        if not imgs:
            continue
        x = torch.from_numpy(np.stack(imgs)).to(device).float().div(255).unsqueeze(1)
        x = (x - 0.5) / 0.25
        prob_mask, prob_cls = run_models(models, x, device)

        for k, i in enumerate(ids):
            has_cls = bool(prob_cls[k] > args.thr_class)
            small = prob_mask[k] > args.thr_pixel
            if not has_cls or int(small.sum()) < args.min_area:
                results[i] = (int(has_cls), "-1")
                continue
            up = F.interpolate(prob_mask[k][None, None], size=shapes[k],
                               mode="bilinear", align_corners=False)[0, 0] > args.thr_pixel
            results[i] = (int(has_cls), rle_encode(up.cpu().numpy().astype(np.uint8)))

    order = [image_id(f) for f in files]
    df = pd.DataFrame({"IdImage": order,
                       "Pneumothorax": [results[i][0] for i in order],
                       "Mask": [results[i][1] for i in order]})
    if not args.three_columns:
        df = df[["IdImage", "Mask"]]
    df.to_csv(args.output, index=False)
    print(f"{args.output} ecrit : {len(df)} lignes, {(df.Mask != '-1').mean():.1%} de masques non vides")


if __name__ == "__main__":
    main()

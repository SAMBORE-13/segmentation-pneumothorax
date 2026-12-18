#!/usr/bin/env python3
"""Script 1 - Classification : pneumothorax (1) ou non (0).

Usage :
    python predict_pneumothorax.py --input DOSSIER_DICOM --output pneumothorax.csv
    python predict_pneumothorax.py --input DOSSIER_DICOM --weights model_A.pt model_B.pt --output pneumothorax.csv

Entree : un dossier contenant des fichiers .dcm (les sous-dossiers sont parcourus).
Sortie : un CSV avec les colonnes IdImage, Pneumothorax (1 = pneumothorax, 0 = non).

Modele : U-Net (encodeur ResNet34) avec une tete de classification ; seule la sortie de
classification est utilisee ici. Si plusieurs fichiers de poids sont fournis, les
probabilites des modeles sont moyennees (ensemble).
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
import segmentation_models_pytorch as smp

SIZE = 256                 # resolution d'entree du modele
DEFAULT_THR_CLASS = 0.4    # seuil du classifieur, choisi sur le jeu de validation
HERE = os.path.dirname(os.path.abspath(__file__))


def load_image(path):
    """Lit un DICOM et applique exactement le pretraitement de l'entrainement."""
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        img = img.max() - img                      # inversion des polarites
    img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    return (img * 255).astype(np.uint8)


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


def class_probability(models, x, device):
    """Probabilite de pneumothorax, moyennee sur les modeles et sur le flip horizontal."""
    c_sum = 0
    with torch.no_grad():
        for m in models:
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                _, c1 = m(x)
                _, c2 = m(x.flip(-1))
            c_sum = c_sum + (torch.sigmoid(c1.float()) + torch.sigmoid(c2.float())) / 2
    return (c_sum / len(models))[:, 0]


def image_id(path):
    return os.path.splitext(os.path.basename(path))[0]


def main():
    ap = argparse.ArgumentParser(description="Prediction pneumothorax (1/0) a partir de DICOM.")
    ap.add_argument("--input", required=True, help="dossier contenant les fichiers .dcm")
    ap.add_argument("--weights", nargs="+", default=None, help="un ou plusieurs fichiers de poids")
    ap.add_argument("--output", default="pneumothorax.csv", help="CSV de sortie")
    ap.add_argument("--thr-class", type=float, default=DEFAULT_THR_CLASS, help="seuil du classifieur")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.input, "**", "*.dcm"), recursive=True))
    if not files:
        sys.exit(f"Aucun fichier .dcm trouve dans {args.input}")

    weights = find_weights(args.weights)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [build_model(w, device) for w in weights]
    print(f"{len(files)} images | {len(models)} modele(s) | appareil : {device}")

    results = {}
    for s in range(0, len(files), args.batch_size):
        imgs, ids = [], []
        for f in files[s:s + args.batch_size]:
            try:
                imgs.append(load_image(f))
                ids.append(image_id(f))
            except Exception as e:                  # image illisible : on le signale
                print(f"ATTENTION : {f} illisible ({e}) -> Pneumothorax = 0", file=sys.stderr)
                results[image_id(f)] = 0
        if not imgs:
            continue
        x = torch.from_numpy(np.stack(imgs)).to(device).float().div(255).unsqueeze(1)
        x = (x - 0.5) / 0.25
        prob = class_probability(models, x, device)
        for i, p in zip(ids, prob.cpu().numpy()):
            results[i] = int(p > args.thr_class)

    order = [image_id(f) for f in files]
    df = pd.DataFrame({"IdImage": order, "Pneumothorax": [results[i] for i in order]})
    df.to_csv(args.output, index=False)
    print(f"{args.output} ecrit : {len(df)} lignes, {df.Pneumothorax.mean():.1%} de pneumothorax predits")


if __name__ == "__main__":
    main()

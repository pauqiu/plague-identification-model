import json
from pathlib import Path, PurePosixPath

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision.models import (
    EfficientNet_B3_Weights,
    MobileNet_V2_Weights,
    efficientnet_b3,
    mobilenet_v2,
)

plt.switch_backend("Agg")

def find_project_root():
    start = Path.cwd().resolve()
    candidates = [start, *start.parents, start / "plague-identification-model"]
    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "reports" / "split.csv").is_file() and (candidate / "models").is_dir():
            return candidate
    raise FileNotFoundError(
        "No se encontró reports/split.csv junto a models/. "
        "Ejecuta el script desde plague-identification-model."
    )


ROOT = find_project_root()
OUT = ROOT / "models" / "test_evaluation"
RESULTS_PATH = OUT / "test_results.json"

CLASSES = [
    "mango_gall_midge",
    "tomato_red_mites",
    "tea_green_mirid",
    "tea_helopeltis",
    "tea_red_mites",
    "healthy",
]
CLASS_TO_IDX = {label: index for index, label in enumerate(CLASSES)}
HEALTHY = CLASS_TO_IDX["healthy"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_path(value):
    original = str(value).strip().replace("\\", "/")
    return ROOT.joinpath(*PurePosixPath(original).parts)


def open_rgb(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode != "RGB":
            raise ValueError(f"Imagen no RGB: {path}")
        return image.copy()


def load_model(builder, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = builder(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model.load_state_dict(checkpoint["state_dict"])
    saved = checkpoint.get("class_to_idx")
    if saved is not None and saved != CLASS_TO_IDX:
        raise ValueError(f"El orden de clases no coincide en {checkpoint_path}")
    model.to(DEVICE).eval()
    return model


def predict(model, transform, frame, batch_size=32):
    predictions = []
    batch = []
    with torch.no_grad():
        for path in frame["resolved_path"]:
            batch.append(transform(open_rgb(path)))
            if len(batch) == batch_size:
                logits = model(torch.stack(batch).to(DEVICE))
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
                batch = []
        if batch:
            logits = model(torch.stack(batch).to(DEVICE))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    return np.asarray(predictions, dtype=int)


def macro_f1(y_true, y_pred):
    scores = []
    for class_index in range(len(CLASSES)):
        true_positive = np.sum((y_true == class_index) & (y_pred == class_index))
        false_positive = np.sum((y_true != class_index) & (y_pred == class_index))
        false_negative = np.sum((y_true == class_index) & (y_pred != class_index))
        precision_denominator = true_positive + false_positive
        recall_denominator = true_positive + false_negative
        precision = true_positive / precision_denominator if precision_denominator else 0.0
        recall = true_positive / recall_denominator if recall_denominator else 0.0
        if precision + recall == 0:
            scores.append(0.0)
        else:
            scores.append(2 * precision * recall / (precision + recall))
    return float(np.mean(scores))


def binary_counts(y_true, y_pred):
    true_pest = y_true != HEALTHY
    pred_pest = y_pred != HEALTHY
    true_positive = int(np.sum(true_pest & pred_pest))
    false_negative = int(np.sum(true_pest & ~pred_pest))
    true_negative = int(np.sum(~true_pest & ~pred_pest))
    false_positive = int(np.sum(~true_pest & pred_pest))
    pest_images = true_positive + false_negative
    healthy_images = true_negative + false_positive
    return {
        "sensitivity": true_positive / pest_images,
        "sensitivity_count": f"{true_positive} de {pest_images}",
        "true_positive": true_positive,
        "false_negative": false_negative,
        "pest_images": pest_images,
        "specificity": true_negative / healthy_images,
        "specificity_count": f"{true_negative} de {healthy_images}",
        "true_negative": true_negative,
        "false_positive": false_positive,
        "healthy_images": healthy_images,
    }


def per_class(y_true, y_pred):
    rows = []
    for class_index, label in enumerate(CLASSES):
        support = int(np.sum(y_true == class_index))
        true_positive = int(np.sum((y_true == class_index) & (y_pred == class_index)))
        predicted = int(np.sum(y_pred == class_index))
        true_negative = int(np.sum((y_true != class_index) & (y_pred != class_index)))
        negative = int(np.sum(y_true != class_index))
        precision = true_positive / predicted if predicted else 0.0
        sensitivity = true_positive / support if support else 0.0
        specificity = true_negative / negative if negative else 0.0
        f1 = 0.0 if precision + sensitivity == 0 else 2 * precision * sensitivity / (precision + sensitivity)
        rows.append({
            "clase": label,
            "soporte": support,
            "aciertos": true_positive,
            "sensibilidad": sensitivity,
            "especificidad": specificity,
            "precision": precision,
            "f1": f1,
        })
    return rows


def subset_counts(y_true, y_pred, mask):
    subset_true = y_true[mask]
    subset_pred = y_pred[mask]
    pest = subset_true != HEALTHY
    missed = int(np.sum(pest & (subset_pred == HEALTHY)))
    pest_images = int(np.sum(pest))
    correct = int(np.sum(subset_true == subset_pred))
    return {
        "correct": correct,
        "images": int(mask.sum()),
        "pest_as_healthy": missed,
        "pest_images": pest_images,
    }


def confusion(y_true, y_pred):
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for true_index, pred_index in zip(y_true, y_pred):
        matrix[int(true_index), int(pred_index)] += 1
    return matrix


def save_confusion(matrix, title, path):
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set_xlabel("Predicción")
    axis.set_ylabel("Clase real")
    axis.set_title(title)
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            axis.text(column, row, int(matrix[row, column]), ha="center", va="center", fontsize=8)
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def metrics(y_true, y_pred, frame):
    missed = int(np.sum((y_true != HEALTHY) & (y_pred == HEALTHY)))
    pest_images = int(np.sum(y_true != HEALTHY))
    correct = int(np.sum(y_true == y_pred))
    matrix = confusion(y_true, y_pred)
    tea = frame["crop"].to_numpy() == "tea"
    by_source = []
    for source, group in frame.groupby("source", sort=True):
        indexes = group.index.to_numpy()
        by_source.append({
            "source": source,
            "correct": int(np.sum(y_true[indexes] == y_pred[indexes])),
            "images": int(len(indexes)),
        })
    return {
        "correct": correct,
        "images": int(len(y_true)),
        "accuracy": correct / len(y_true),
        "macro_f1": macro_f1(y_true, y_pred),
        "pest_as_healthy": {
            "missed": missed,
            "pest_images": pest_images,
            "rate": missed / pest_images,
        },
        "pest_versus_healthy": binary_counts(y_true, y_pred),
        "per_class": per_class(y_true, y_pred),
        "tea": subset_counts(y_true, y_pred, tea),
        "by_source": by_source,
        "confusion": matrix.tolist(),
    }


def check_validation(model, transform, validation, expected_correct, expected_missed, name):
    y_true = validation["final_label"].map(CLASS_TO_IDX).to_numpy()
    y_pred = predict(model, transform, validation)
    correct = int(np.sum(y_true == y_pred))
    missed = int(np.sum((y_true != HEALTHY) & (y_pred == HEALTHY)))
    print(f"Validación {name}: {correct}/942, plaga como sana {missed}/578", flush=True)
    if correct != expected_correct or missed != expected_missed:
        raise RuntimeError(
            f"{name} no reprodujo la validación guardada "
            f"({correct} aciertos, {missed} plagas como sanas)."
        )


def main():
    if DEVICE.type != "cuda":
        raise RuntimeError("No hay CUDA.")
    if RESULTS_PATH.is_file():
        raise RuntimeError(f"La prueba ya fue evaluada: {RESULTS_PATH}")

    frame = pd.read_csv(ROOT / "reports" / "split.csv")
    required = {"path", "final_label", "split", "source", "crop"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas: {sorted(missing)}")
    frame["resolved_path"] = frame["path"].map(resolve_path)
    validation = frame.loc[frame["split"] == "validation"].reset_index(drop=True)
    test = frame.loc[frame["split"] == "test"].reset_index(drop=True)
    if len(validation) != 942 or len(test) != 942:
        raise RuntimeError("El reparto no tiene 942 fotos de validación y 942 de prueba.")
    for split_frame, split_name in ((validation, "validación"), (test, "prueba")):
        missing_files = [path for path in split_frame["resolved_path"] if not path.is_file()]
        if missing_files:
            raise FileNotFoundError(f"Faltan {len(missing_files)} fotos de {split_name}. Ejemplo: {missing_files[0]}")

    specs = [
        {
            "name": "EfficientNet-B3 afinada",
            "key": "efficientnet_b3",
            "builder": efficientnet_b3,
            "checkpoint": ROOT / "models" / "efficientnet_b3_finetune" / "best_state_dict.pt",
            "transform": EfficientNet_B3_Weights.IMAGENET1K_V1.transforms(),
            "expected_correct": 915,
            "expected_missed": 5,
        },
        {
            "name": "MobileNetV2 capa final",
            "key": "mobilenet_v2_head",
            "builder": mobilenet_v2,
            "checkpoint": ROOT / "models" / "mobilenet_v2_head" / "best_state_dict.pt",
            "transform": MobileNet_V2_Weights.IMAGENET1K_V2.transforms(),
            "expected_correct": 890,
            "expected_missed": 10,
        },
        {
            "name": "MobileNetV2 afinada",
            "key": "mobilenet_v2_finetune",
            "builder": mobilenet_v2,
            "checkpoint": ROOT / "models" / "mobilenet_v2_finetune" / "best_state_dict.pt",
            "transform": MobileNet_V2_Weights.IMAGENET1K_V2.transforms(),
            "expected_correct": 911,
            "expected_missed": 6,
        },
    ]

    results = []
    predictions = test[["path", "final_label", "source", "crop"]].copy()
    for spec in specs:
        print(f"Cargando {spec['name']}", flush=True)
        model = load_model(spec["builder"], spec["checkpoint"])
        check_validation(
            model,
            spec["transform"],
            validation,
            spec["expected_correct"],
            spec["expected_missed"],
            spec["name"],
        )
        print(f"Prueba {spec['name']}", flush=True)
        y_true = test["final_label"].map(CLASS_TO_IDX).to_numpy()
        y_pred = predict(model, spec["transform"], test)
        measured = metrics(y_true, y_pred, test)
        measured["name"] = spec["name"]
        measured["key"] = spec["key"]
        results.append(measured)
        predictions[spec["key"]] = [CLASSES[index] for index in y_pred]
        save_confusion(
            np.asarray(measured["confusion"]),
            f"Matriz de confusión en prueba. {spec['name']}",
            OUT / f"confusion_{spec['key']}.png",
        )
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": "test",
        "images": 942,
        "selection": "El modelo final se eligió con la macro-F1 de validación antes de abrir la prueba.",
        "final_model": "efficientnet_b3",
        "test_opened_once": True,
        "retrained_after_test": False,
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(0),
        "models": results,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    predictions.to_csv(OUT / "predictions.csv", index=False)
    print("Guardado en", RESULTS_PATH, flush=True)
    for measured in results:
        binary = measured["pest_versus_healthy"]
        print(
            f"{measured['name']}: {measured['correct']} de {measured['images']}, "
            f"macro-F1 {measured['macro_f1']:.3f}, "
            f"plaga como sana {measured['pest_as_healthy']['missed']} de {measured['pest_as_healthy']['pest_images']}, "
            f"sensibilidad {binary['sensitivity_count']}, especificidad {binary['specificity_count']}, "
            f"té {measured['tea']['correct']} de {measured['tea']['images']}",
            flush=True,
        )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()

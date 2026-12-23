"""Поиск и распознавание дорожных знаков: те же функции, что в блокноте traffic_signs.ipynb."""
from pathlib import Path

import cv2
import numpy as np
from skimage.feature import hog

SEED = 42
SIZE = 48              # сторона окна, в котором считаются признаки
BG = 43                # номер класса «Фон»
CHROMA_LEVELS = (0.02, 0.04, 0.07, 0.11, 0.16)  # пороги цветности
MIN_MARGIN = 1.0       # насколько оценка знака должна превысить оценку фона
NAMES = ['Огр. 20','Огр. 30','Огр. 50','Огр. 60','Огр. 70','Огр. 80','Конец огр. 80','Огр. 100','Огр. 120',
 'Обгон запрещён','Обгон грузовым запрещён','Пересечение с второстепенной','Главная дорога','Уступи дорогу','Стоп',
 'Движение запрещено','Грузовым запрещено','Въезд запрещён','Прочие опасности','Опасный поворот налево',
 'Опасный поворот направо','Опасные повороты','Неровная дорога','Скользкая дорога','Сужение справа','Дорожные работы',
 'Светофор','Пешеходы','Дети','Велосипедисты','Гололёд','Дикие животные','Конец всех огр.','Поворот направо',
 'Поворот налево','Движение прямо','Прямо или направо','Прямо или налево','Объезд справа','Объезд слева',
 'Круговое движение','Конец запрета обгона','Конец запрета обгона грузовым','Фон']
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2), block_norm='L2-Hys')
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
CONDITIONS = ['Исходные', 'Темно', 'Засветка', 'Шум', 'Размытие', 'Перекрытие']

with np.load(Path(__file__).parent / 'data' / 'svm_weights.npz') as saved:
    weights, bias = saved['weights'], saved['bias']


def chroma(rgb):
    """Карты красноты, синевы и желтизны, почти не зависящие от яркости."""
    r, g, b = cv2.split(rgb.astype(np.float32) + 1)
    total = r + g + b
    red = np.minimum(r - g, r - b) / total
    blue = (b - r) / total
    yellow = np.minimum(r - b, g - b) / total
    return [np.maximum(0, channel) for channel in (red, blue, yellow)]


def preprocess(rgb):
    """Единый размер и сглаживание шума."""
    crop = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(crop, (0, 0), 1.0)


def features(rgb):
    """Вектор из 1764 чисел HOG и 48 чисел цвета."""
    smooth = preprocess(rgb)
    shape = hog(cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY), **HOG_PARAMS)
    color = [cv2.resize(ch, (4, 4), interpolation=cv2.INTER_AREA).ravel() for ch in chroma(smooth)]
    return np.concatenate([shape, *(4 * c for c in color)]).astype(np.float32)


def feature_matrix(images):
    return np.stack([features(image) for image in images])


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    """Площадь пересечения рамок, делённая на площадь объединения."""
    common = intersection(a, b)
    return common / max(1, area(a) + area(b) - common)


def color_masks(rgb):
    """Бинарные маски: три цвета на пяти порогах."""
    maps = chroma(cv2.GaussianBlur(rgb, (3, 3), 0))
    return [np.uint8(channel > level) * 255 for channel in maps for level in CHROMA_LEVELS]


def proposals(masks):
    """Рамки областей, похожих на знак по размеру и форме."""
    unique = {}
    for mask in masks:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if min(w, h) < 10 or max(w, h) > 320 or not 0.55 <= w / h <= 1.65:
                continue
            if cv2.contourArea(cv2.convexHull(contour)) >= 0.2 * w * h:
                box = (x, y, x + w, y + h)
                unique[tuple(round(v / 2) for v in box)] = box
    return list(unique.values())


def padded_crop(image, box):
    """Вырезает рамку с отступом 8%, как в обучающих данных."""
    x, y, r, b = box[:4]
    pad = round(0.08 * max(r - x, b - y))
    return image[max(0, y - pad):b + pad, max(0, x - pad):r + pad]


def nms(detections):
    """Из пересекающихся рамок оставляет самую уверенную."""
    kept = []
    for det in sorted(detections, key=lambda d: d[5], reverse=True):
        if all(iou(det, k) < 0.35 and intersection(det, k) <= 0.6 * min(area(det), area(k)) for k in kept):
            kept.append(det)
    return kept


def scores(matrix, model=None):
    w, b = model or (weights, bias)
    return matrix @ w.T + b


def classify_boxes(image, boxes, model=None):
    """Для каждой рамки: лучший класс знака и отрыв от фона."""
    if not boxes:
        return []
    decisions = scores(feature_matrix(padded_crop(image, box) for box in boxes), model)
    labels = decisions[:, :BG].argmax(axis=1)
    margins = decisions[:, :BG].max(axis=1) - decisions[:, BG]
    return [(*box, int(label), float(margin)) for box, label, margin in zip(boxes, labels, margins)]


def detect(image, masks=color_masks, min_margin=MIN_MARGIN):
    """Полный конвейер: маски → контуры → HOG и цвет → SVM → NMS."""
    candidates = classify_boxes(image, proposals(masks(image)))
    return nms([det for det in candidates if det[5] >= min_margin])


def distort(image, condition, rng, boxes=None):
    """Портит изображение. Перекрытие накладывается на каждую рамку из boxes."""
    height, width = image.shape[:2]
    x = image.astype(np.float32)
    if condition == 'Темно':
        x *= 0.35
    elif condition == 'Засветка':
        x = 1.7 * x + 55
    elif condition == 'Шум':
        x += rng.normal(0, 24, x.shape)
    elif condition == 'Размытие':
        x = cv2.blur(x, (5, 1))
    elif condition == 'Перекрытие':
        for left, top, right, bottom, *_ in boxes if boxes is not None else [(0, 0, width, height)]:
            w, h = (right - left) // 2, (bottom - top) // 2
            col, row = left + rng.integers(0, w + 1), top + rng.integers(0, h + 1)
            x[row:row+h, col:col+w] = 127
    elif condition == 'Ракурс':
        src = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * (width - 1, height - 1)
        dst = np.float32([[0.17, 0.10], [0.94, 0], [0.98, 1], [0.06, 0.85]]) * (width - 1, height - 1)
        x = cv2.warpPerspective(x, cv2.getPerspectiveTransform(np.float32(src), np.float32(dst)), (width, height),
                                borderMode=cv2.BORDER_REPLICATE)
    return np.clip(x, 0, 255).astype(np.uint8)

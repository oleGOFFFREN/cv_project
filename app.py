"""Приложение Streamlit: распознавание дорожных знаков классическими методами."""
import json
from pathlib import Path
from time import perf_counter

import altair as alt
import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import streamlit as st

import detector as dt

DATA = Path(__file__).parent / 'data'
FONT = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf' / 'DejaVuSans.ttf'
BLUE, ORANGE, GREY = '#2a78d6', '#eb6834', '#b8b7b2'
ANSWER, TRUTH, CANDIDATE = (255, 140, 0), (0, 191, 255), (40, 200, 40)
ZOOM = 1.6  # кадр увеличивается, чтобы подписи были чёткими


# --- Данные и вычисления ---
@st.cache_data
def load_json(name):
    return json.loads((DATA / name).read_text(encoding='utf-8'))


@st.cache_data(max_entries=8)
def decode_photo(raw):
    """Читает JPEG или PNG и уменьшает до 960 пикселей. Если файл не читается, возвращает None."""
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    if bgr is None:
        return None
    scale = min(1, 960 / max(bgr.shape[:2]))
    if scale < 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@st.cache_data(max_entries=32, show_spinner='Обрабатываю кадр…')
def analyse(raw, condition, truth):
    """Искажает кадр и оценивает всех кандидатов. Порог применяется позже, поэтому меняется мгновенно."""
    image = decode_photo(raw)
    targets = truth if truth is not None else dt.detect(image)
    image = dt.distort(image, condition, np.random.default_rng(dt.SEED), targets)
    tic = perf_counter()
    boxes = dt.proposals(dt.color_masks(image))
    candidates = dt.classify_boxes(image, boxes)
    return image, boxes, candidates, 1000 * (perf_counter() - tic)


def check_answers(detections, truth):
    """Сравнивает ответы с разметкой. Возвращает вердикт для каждой рамки и пропущенные знаки."""
    verdicts, used = [], set()
    for det in detections:
        overlap, index = max(((dt.iou(det, gt), i) for i, gt in enumerate(truth) if i not in used), default=(0, -1))
        if overlap < 0.5:
            verdicts.append('❌ лишняя рамка')
            continue
        used.add(index)
        name = dt.NAMES[truth[index][4]]
        verdicts.append('✅ верно' if det[4] == truth[index][4] else f'⚠️ неверный класс, на фото «{name}»')
    return verdicts, [dt.NAMES[gt[4]] for i, gt in enumerate(truth) if i not in used]


# --- Рисование ---
def draw_boxes(image, boxes, color, width=2):
    canvas = image.copy()
    for x, y, r, b, *_ in boxes:
        cv2.rectangle(canvas, (x, y), (r, b), color, width)
    return canvas


def draw_answer(image, detections, truth):
    """Кадр с ответами программы, разметкой и подписями, которые не накладываются друг на друга."""
    big = cv2.resize(image, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
    picture = Image.fromarray(big)
    canvas, font = ImageDraw.Draw(picture), ImageFont.truetype(str(FONT), 21)
    for x, y, r, b, _ in truth:
        canvas.rectangle([v * ZOOM + d for v, d in zip((x, y, r, b), (-6, -6, 6, 6))], outline=TRUTH, width=3)
    placed = []
    for number, (x, y, r, b, label, _) in enumerate(detections, 1):
        canvas.rectangle([v * ZOOM for v in (x, y, r, b)], outline=ANSWER, width=4)
        text = f'{number}. {dt.NAMES[label]}'
        width = canvas.textlength(text, font=font) + 14
        left = x * ZOOM - width - 10 if (r * ZOOM + width + 10) > picture.width else r * ZOOM + 10
        top = min(y * ZOOM, picture.height - 32)
        while any(abs(top - t) < 32 and left < l + w and l < left + width for l, t, w in placed):
            top += 4
        placed.append((left, top, width))
        canvas.rectangle([left, top, left + width, top + 30], fill=(27, 36, 48))
        canvas.text((left + 7, top + 2), text, font=font, fill='white')
    return picture


def heat(channel):
    """Карта цвета в оттенках серого: чем светлее, тем больше доля цвета."""
    return np.uint8(np.clip(channel / 0.3, 0, 1) * 255)


def bars(frame, value, name, color=BLUE, best=None, percent=False):
    """Горизонтальные столбцы с подписанными значениями. Строка best выделяется цветом."""
    fmt = '.1%' if percent else '.3f'
    base = alt.Chart(frame).encode(y=alt.Y(name, sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                                   x=alt.X(value, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%' if percent else '.1f')),
                                   tooltip=[name, alt.Tooltip(value, format=fmt)])
    fill = alt.value(color) if best is None else alt.condition(alt.datum[name] == best, alt.value(BLUE), alt.value(GREY))
    return (base.mark_bar(size=20, cornerRadiusEnd=4).encode(color=fill)
            + base.mark_text(align='left', dx=5).encode(text=alt.Text(value, format=fmt))).properties(height=38 * len(frame) + 40)


# --- Страница ---
st.set_page_config(page_title='Распознавание дорожных знаков', page_icon='🚸', layout='wide')
results, annotations = load_json('results.json'), load_json('scenes.json')

with st.sidebar:
    st.header('Кадр')
    source = st.radio('Источник', ['Сцена из проверки', 'Своё фото'])
    raw, truth, title = None, None, ''
    if source == 'Сцена из проверки':
        keys = sorted(annotations)
        scene = st.selectbox('Сцена', keys, index=keys.index('00671'),
                             format_func=lambda key: f'{key}, знаков: {len(annotations[key])}')
        raw, truth, title = (DATA / 'scenes' / f'{scene}.jpg').read_bytes(), annotations[scene], f'Сцена {scene}'
    else:
        upload = st.file_uploader('Фото дороги', type=['jpg', 'jpeg', 'png'])
        if upload:
            raw, title = upload.getvalue(), 'Своё фото'
    condition = st.selectbox('Условие съёмки', dt.CONDITIONS)
    margin = st.slider('Порог уверенности', 0.0, 3.0, dt.MIN_MARGIN, 0.1,
                       help='Насколько оценка знака должна превысить оценку фона. Итоги проекта посчитаны при пороге 1,0.')
    show_truth = st.checkbox('Показать разметку', value=True, disabled=truth is None)

st.title('Распознавание дорожных знаков')
st.caption('Классические методы: цвет, контуры, HOG и линейная SVM. Автор: Данил Хохлов')
tab_answer, tab_steps, tab_results, tab_errors, tab_about = st.tabs(
    ['Распознавание', 'Шаги обработки', 'Результаты', 'Ошибки', 'О проекте'])

problem = None
if raw is None:
    problem = 'Загрузите фото в панели слева.'
elif decode_photo(raw) is None:
    problem = 'Не удалось прочитать файл. Подойдёт JPEG или PNG.'

if problem:
    tab_answer.info(problem)
    tab_steps.info(problem)
else:
    image, boxes, candidates, elapsed = analyse(raw, condition, truth)
    detections = dt.nms([det for det in candidates if det[5] >= margin])
    shown_truth = truth if truth and show_truth else []

    with tab_answer:
        picture, answers = st.columns([5, 3], gap='large')
        picture.image(draw_answer(image, detections, shown_truth), width='stretch')
        picture.caption(f'{title}, условие «{condition}». Оранжевая рамка: ответ программы.'
                        + (' Голубая: разметка.' if shown_truth else ''))
        with answers:
            found, spent = st.columns(2)
            found.metric('Найдено знаков', len(detections))
            spent.metric('Время обработки', f'{elapsed:.0f} мс')
            verdicts, missed = check_answers(detections, truth or [])
            for number, (det, verdict) in enumerate(zip(detections, verdicts), 1):
                thumb, text = st.columns([1, 4], vertical_alignment='center')
                thumb.image(cv2.resize(dt.padded_crop(image, det), (96, 96), interpolation=cv2.INTER_CUBIC), width=64)
                line = f'**{number}. {dt.NAMES[det[4]]}**, уверенность {det[5]:.1f}'
                text.markdown(line + (f'  \n{verdict}' if truth is not None else ''))
            if missed:
                st.warning('Пропущены: ' + ', '.join(missed))
            if truth == []:
                st.info('По разметке знаков на этой сцене нет.')

    with tab_steps:
        smooth = cv2.GaussianBlur(image, (3, 3), 0)
        red, blue, yellow = dt.chroma(smooth)
        level = st.select_slider('Порог маски (в программе используются все пять)', dt.CHROMA_LEVELS, value=0.07)
        mask = np.uint8(np.maximum.reduce([red, blue, yellow]) > level) * 255
        steps = [('1. Фильтр Гаусса', smooth, 'Убирает мелкий шум'),
                 ('2. Карта красноты', heat(red), 'Доля красного почти не зависит от яркости'),
                 ('3. Карта синевы', heat(blue), 'То же для синего. Есть и карта желтизны'),
                 ('4. Маска', mask, f'Пиксели, где доля цвета больше {level}'),
                 (f'5. Кандидаты: {len(boxes)}', draw_boxes(image, boxes, CANDIDATE), 'Рамки по контурам, подходящие по размеру и форме'),
                 (f'6. Ответ: {len(detections)}', draw_boxes(image, detections, ANSWER, 3), 'HOG и цвет → SVM → удаление повторов (NMS)')]
        for start in (0, 3):
            for column, (name, picture_step, note) in zip(st.columns(3), steps[start:start + 3]):
                column.markdown(f'**{name}**')
                column.image(picture_step, width='stretch')
                column.caption(note)

scenes = pd.DataFrame(results['scenes'], columns=['Условие', 'Найдено', 'Лишних рамок', 'F1 рамки', 'F1 рамки и класса',
                                                  'HSV: найдено', 'HSV: лишних', 'HSV: F1 рамки'])
stages = dict(results['stages'])

with tab_results:
    cards = [('Точность на знаках', f'{results["accuracy"]:.1%}'), ('Macro-F1', f'{results["macro_f1"]:.3f}'),
             ('Найдено на сценах', f'{scenes["Найдено"][0]} из {results["n_truth"]}'),
             ('Найдено и названо верно', f'{stages["Найден и назван верно"]} из {results["n_truth"]}'),
             ('Лишних рамок', str(scenes['Лишних рамок'][0]))]
    for column, (name, value) in zip(st.columns(5), cards):
        column.metric(name, value)
    st.caption(f'Проверка: {results["n_signs"]} отдельных знаков и {results["n_scenes"]} дорожных сцен, '
               'которые не использовались при обучении и настройке.')
    left, right = st.columns(2, gap='large')
    with left:
        st.subheader('Признаки и классификаторы')
        st.altair_chart(bars(pd.DataFrame(results['comparison'].items(), columns=['Метод', 'Точность']),
                             'Точность', 'Метод', best='HOG + линейная SVM', percent=True))
        st.caption('Одинаковые 1032 обучающих кадра, без признаков цвета.')
    with right:
        st.subheader('Отдельные знаки при искажениях')
        st.altair_chart(bars(pd.DataFrame(results['robustness'].items(), columns=['Условие', 'Точность']),
                             'Точность', 'Условие', percent=True))
    st.subheader(f'Сколько знаков из {results["n_truth"]} найдено на сценах')
    found = scenes[['Условие', 'Найдено', 'HSV: найдено']].rename(columns={'Найдено': 'Цветность', 'HSV: найдено': 'Пороги HSV'})
    st.altair_chart(alt.Chart(found.melt('Условие', var_name='Сегментация', value_name='Найдено')).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X('Условие', sort=None, title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset('Сегментация', sort=None),
        y=alt.Y('Найдено', scale=alt.Scale(domain=[0, results['n_truth']])),
        color=alt.Color('Сегментация', sort=None, scale=alt.Scale(range=[BLUE, ORANGE]), legend=alt.Legend(orient='top', title=None)),
        tooltip=['Условие', 'Сегментация', 'Найдено']).properties(height=300))
    st.dataframe(scenes.style.format({name: '{:.3f}' for name in scenes if 'F1' in name}), hide_index=True)

with tab_errors:
    left, right = st.columns(2, gap='large')
    confusion = np.array(results['confusion'])
    wrong = confusion.copy()
    np.fill_diagonal(wrong, 0)
    with left:
        st.subheader('Где теряются знаки на сценах')
        st.dataframe(pd.DataFrame(results['stages'], columns=['Этап', 'Знаков']), hide_index=True)
        for name, hit, total in results['sizes']:
            st.markdown(f'Знаки {name}: найдено **{hit} из {total}**')
    with right:
        st.subheader('Какие классы путаются')
        pairs = [np.unravel_index(flat, wrong.shape) for flat in np.argsort(-wrong.ravel(), kind='stable')[:8]]
        st.dataframe(pd.DataFrame([[dt.NAMES[a], dt.NAMES[b], f'{wrong[a, b]} из {confusion[a].sum()}'] for a, b in pairs],
                                  columns=['На фото', 'Ответ программы', 'Случаев']), hide_index=True)
    st.subheader('Матрица ошибок')
    share = confusion / confusion.sum(axis=1, keepdims=True)
    cells = pd.DataFrame([(a, b, share[a, b], dt.NAMES[a], dt.NAMES[b]) for a in range(dt.BG) for b in range(dt.BG)],
                         columns=['Класс', 'Ответ', 'Доля', 'На фото', 'Ответ программы'])
    st.altair_chart(alt.Chart(cells).mark_rect().encode(
        x=alt.X('Ответ:O', title='Предсказанный класс', axis=alt.Axis(labelAngle=0)), y=alt.Y('Класс:O', title='Истинный класс'),
        color=alt.Color('Доля', scale=alt.Scale(range=['#f4f7fb', '#0d3f7a'], domain=[0, 1])),
        tooltip=['На фото', 'Ответ программы', alt.Tooltip('Доля', format='.0%')]).properties(height=620, width=760), width='content')
    st.caption('Наведите курсор на клетку, чтобы увидеть названия классов.')
    st.info('Примеры для показа: сцена 00612 (два верных ответа и четыре лишние рамки), сцена 00615 (мелкие тёмные знаки пропущены).')

with tab_about:
    st.markdown(f'''
**Задача.** Найти дорожные знаки на фотографии с автомобильной камеры и определить их класс (43 класса) без нейронных сетей.

| Шаг | Метод | Зачем |
|---|---|---|
| Фильтрация | Фильтр Гаусса | Убирает шум, который портит градиенты |
| Сегментация | Нормированная цветность, пять порогов | Мало зависит от яркости кадра |
| Кандидаты | Морфология, контуры, проверка размера и формы | Быстро дают рамки, похожие на знак |
| Признаки | HOG и карта цвета 4×4 | Описывают форму, рисунок и цвет |
| Классификация | Линейная SVM, 43 класса и «Фон» | Быстрая и точная на длинных векторах |
| Повторы | NMS | Оставляет одну рамку на знак |

**Данные.** Обучение: {results["train_signs"]} знаков GTSRB и {results["train_scenes"]} сцен GTSDB. Проверка: {results["n_signs"]} знаков и {results["n_scenes"]} сцен.

**Ограничения.** Хуже распознаются мелкие, закрытые и серые знаки. Сильный шум мешает поиску. Красные предметы иногда принимаются за знаки. Модель обучена на немецких знаках.

[Код проекта и блокнот на GitHub](https://github.com/oleGOFFFREN/cv_project)
''')

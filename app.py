"""Run with python -m streamlit run app.py"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from vision import predict, segment

ROOT = Path(__file__).resolve().parent
MODELS = {'Custom CNN': 'cnn', 'MobileNetV2': 'transfer'}

st.set_page_config(page_title='Digit Reader · Arabic-Indic handwriting', page_icon='✍️',
                   layout='centered')
st.html(ROOT / 'style.css')


@st.cache_resource(show_spinner=False)
def get_model(name):
    # Load TensorFlow only when there is an image to read.
    from train import load_model
    return load_model(MODELS[name])


def read_upload(file):
    if not file.size:
        raise ValueError('This file is empty. Choose a JPG or PNG image.')
    gray = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError('This image could not be opened. Try another JPG or PNG.')
    if max(gray.shape) > 1400:
        ratio = 1400 / max(gray.shape)
        h, w = gray.shape
        gray = cv2.resize(gray, (max(1, round(w*ratio)), max(1, round(h*ratio))),
                          interpolation=cv2.INTER_AREA)
    return gray


def result_card(name, number, scores):
    arabic = number.translate(str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩'))
    st.html(f"""
    <section class="result">
      <strong>{name}</strong>
      <div class="digits" dir="ltr">{arabic}</div>
      <div class="latin" dir="ltr">{number}</div>
      <div class="score">Lowest digit confidence <b>{min(scores):.1%}</b></div>
    </section>
    """)


st.html("""
<div class="topbar">
  <div class="brand"><span class="mark" aria-hidden="true"></span>Digit Reader</div>
  <span class="local">Runs locally</span>
</div>
<div class="intro">
  <h1>Arabic-Indic digit recognition</h1>
  <p>Read a handwritten number from a photo or scan.</p>
</div>
""")

available = [name for name, key in MODELS.items()
             if (ROOT / 'models' / f'{key}.weights.h5').is_file()]
if not available:
    st.error('Model weights are missing. Extract the entire project folder and restart the app.')
    st.stop()

with st.container(key='reader'):
    options = available + ['Compare both'] if len(available) == 2 else available
    choice = st.segmented_control('Recognition model', options, default=options[0],
                                  required=True, width='stretch')
    upload = st.file_uploader('Handwriting image', type=['png', 'jpg', 'jpeg'],
                              max_upload_size=12, label_visibility='collapsed')
    st.html('<div class="tip"><b>For best results</b> &nbsp; Use one line on plain paper and leave a gap between digits.</div>')

if upload is None:
    st.stop()

try:
    gray = read_upload(upload)
    binary, boxes, crops = segment(gray)
except (ValueError, cv2.error) as error:
    st.warning(str(error) if isinstance(error, ValueError) else 'Try a smaller, clearer image.')
    st.stop()
if not boxes:
    st.warning('No digits found. Try a closer crop with clear ink and even lighting.')
    st.stop()

st.subheader('Recognition result', anchor=False)
selected = available if choice == 'Compare both' else [choice]
readings = []
for column, name in zip(st.columns(len(selected)), selected):
    with column:
        with st.spinner(f'Reading with {name}…'):
            number, scores = predict(get_model(name), crops)
        result_card(name, number, scores)
        readings.append(number)
if len(set(readings)) > 1:
    st.warning('The models disagree. Check each digit against the image below.')

st.subheader('Detected digits', anchor=False)
marked = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
for x, y, w, h in boxes:
    cv2.rectangle(marked, (x-2, y-2), (x+w+1, y+h+1), (63, 80, 224), 2)
image_width = min(850, max(160, gray.shape[1]*2))
st.image(marked, width=image_width)
st.caption(f'{len(crops)} detected · Ordered from left to right · 28 × 28 pixels per crop')
st.image(np.hstack(crops), width=min(76*len(crops), 850), clamp=True)
with st.expander('View the processed image'):
    st.image(binary, width=image_width)

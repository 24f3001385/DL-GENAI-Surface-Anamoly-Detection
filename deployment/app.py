from pathlib import Path
import os
import urllib.request
import csv
import io
import streamlit as st
from PIL import Image
from inference import load_model, predict, overlay, rle_encode, CLASSES, COLORS, H, W

st.set_page_config(page_title='SurfaceGuard AI', page_icon='🛡️', layout='wide')
st.title('SurfaceGuard AI')
st.caption('Industrial steel surface defect segmentation | EfficientNet-B3 U-Net (Exp11)')
st.markdown('Upload a grayscale steel strip image to identify and visualize four independent defect masks. This demonstration uses one trained model, not the full Ensemble V4.')
MODEL_FILE = Path(__file__).resolve().parent / 'surfaceguard_b3.pt'
MODEL_URL = "https://github.com/24f3001385/DL-GENAI-Surface-Anamoly-Detection/releases/download/v1.0/surfaceguard_b3.pt"

@st.cache_resource
def get_model():
    if not MODEL_FILE.exists():
        temp = MODEL_FILE.with_suffix('.download')
        try:
            urllib.request.urlretrieve(MODEL_URL, temp)
            os.replace(temp, MODEL_FILE)
        finally:
            temp.unlink(missing_ok=True)
    return load_model(MODEL_FILE)

with st.sidebar:
    st.header('Inference settings')
    post = st.checkbox('Class-specific postprocessing', value=True)
    tta = st.checkbox('Four-view test-time augmentation (slower)', value=False)
    st.caption('CPU mode • input 128 × 800 • 4 sigmoid outputs')
    st.write('Legend')
    for name, color in zip(CLASSES, COLORS):
        rgb = ','.join(str(int(v)) for v in color)
        st.markdown(f'<span style="color:rgb({rgb})">●</span> Defect {name}', unsafe_allow_html=True)
    st.caption('Research demonstration; not a certified industrial inspection system.')

file = st.file_uploader('Upload a steel image (PNG, JPG or BMP)', type=['png','jpg','jpeg','bmp'])
if file:
    try:
        image = Image.open(file)
        image.load()
        st.image(image.convert('L'), caption='Uploaded image', use_container_width=True)
        if image.size != (W,H):
            st.info('The image is resized to 800 × 128 pixels to match the training input.')
        if st.button('Detect defects', type='primary'):
            with st.spinner('Loading trained model and computing predictions…'):
                model = get_model()
                gray, probs, masks = predict(model, image, tta=tta, postprocess=post)
            st.subheader('Segmentation result')
            st.image(overlay(gray,masks), caption='Defect overlay (overlaps blend colors)', use_container_width=True)
            cols = st.columns(4)
            for i, col in enumerate(cols):
                area = int(masks[i].sum())
                with col:
                    st.markdown(f'**Defect {CLASSES[i]}**')
                    st.metric('Detected pixels', area)
                    st.caption(f'Peak pixel probability: {probs[i].max():.3f}')
                    st.image(masks[i].astype('uint8')*255, clamp=True, use_container_width=True)
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(['image_id','defect','rle'])
            for name, mask in zip(CLASSES,masks):
                writer.writerow([file.name, f'defect_{name.lower()}', rle_encode(mask)])
            st.download_button('Download predicted masks (RLE CSV)', buf.getvalue(), 'surfaceguard_predictions.csv', 'text/csv')
            if not masks.any():
                st.info('No defect masks met the selected prediction criteria.')
    except Exception as exc:
        st.error(f'Prediction could not be completed: {exc}')
        st.caption('Check the image, the published model release and the app logs.')
else:
    st.info('Upload a steel strip image to begin.')

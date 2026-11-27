# Handwriting OCR App

A web app that converts photos of handwriting into digital text.

**Live demo:** https://handwriting-ocr.streamlit.app/
(It may be slow because of memory limits on Streamlit Cloud.)

## Features
- Upload multiple images at once
- Separate modes for single lines and full pages

## How it works
1. In full-page mode, OpenCV and NumPy split the page into individual lines.
2. Microsoft's pretrained TrOCR model reads each line.
3. The text is displayed in a Streamlit interface.

## Run locally
This can be much faster than the Streamlit Cloud version, recommended if you want fast inference.
    git clone https://github.com/abdullahc09/handwriting-ocr-app.git
    cd handwriting-ocr-app
    pip install -r requirements.txt
    streamlit run app.py

## Examples
![Uploading an image](image.png)
![Output](image-1.png)

## Limitations
- Pages involving diagrams are not supported and may produce incorrect text.
- The model is more likely to hallucinate text when handwriting is more messy.
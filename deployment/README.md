# SurfaceGuard AI — deployment

Single-model CPU demo of the project's trained EfficientNet-B3 U-Net (Exp11). The final Kaggle ensemble is a separate pipeline. No retraining is needed.

## 1. Export your trained model from Kaggle
Attach `exp11-effb3-unet-bestfinal` to a new notebook (or reuse the final notebook's loaded `effb3_model`). Install `segmentation-models-pytorch` if necessary, using the same compatible environment as the final notebook. Paste `export_kaggle.py` into a cell and execute. Download `/kaggle/working/surfaceguard_b3.pt` after the export verification succeeds. If the Kaggle PyTorch version is newer than 2.10, use a compatible CPU version in requirements.txt; the version shipped here is 2.10.0+cpu.

## 2. Create public GitHub repository
Only make the model and demo public if permitted by the course and competition. Create `surfaceguard-ai-demo` under `24f3001385`. Upload `app.py`, `inference.py`, `requirements.txt`, and this README to the main branch. Do not upload tokens, Kaggle credentials or training data. The release URL in app.py assumes that exact repository name. If you use a different one, edit MODEL_URL.

## 3. Upload model as a GitHub release asset
Go to Releases > Draft a new release. Tag `v1.0`, title `SurfaceGuard AI model`. Attach the exported `surfaceguard_b3.pt`, then publish. Open the asset download link in a private browser tab to verify it works. You can also put the model in the app folder for local use.

## 4. Deploy
Open https://share.streamlit.io/ and connect GitHub. Create an app from the repository above, branch `main`, entry point `app.py`. Choose Python 3.12 in advanced settings if offered. Deploy, upload a permitted steel sample, click Detect defects, confirm overlays and CSV download. The app can take time to cold start, especially on CPU; default mode runs one forward pass. Optional TTA is slower. Public free-tier quotas and service availability are subject to the provider. Copy the actual deployed URL to your official deployment submission form.

## Notes
The preprocessing follows the final notebook's grayscale branch. The postprocessing arrays follow the Exp11 W&B record in recorded order, assumed A–D; check the original training notebook to confirm the mapping. Filtering uses the final notebook's strict area and gate checks. Postprocessing and TTA can be toggled; the combination is not a separately verified validation result. This is a research demo, not a production inspection system.

Local: `pip install -r requirements.txt` then `streamlit run app.py` with the exported model next to app.py.

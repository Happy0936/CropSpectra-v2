---
title: CropSpectra
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Detect tomato, potato and pepper leaf diseases from a photo
---

# 🌾 CropSpectra v2 - AI-Powered Crop Disease Detection

**CropSpectra** detects diseases in **Tomato, Potato and Bell Pepper** leaves from a photo, using a deep-learning model (MobileNetV2 transfer learning) trained on the PlantVillage dataset. Results can be read aloud and translated into Hindi, Bengali, Marathi and Bhojpuri.

This is a cleaned-up and bug-fixed version of the original [CropSpectra_](https://github.com/Happy0936/CropSpectra_) project. See [What changed in v2](#-what-changed-in-v2).

🎬 **Demo video:** [Google Drive](https://drive.google.com/file/d/1mtTWTxgSH-9ywMLUkEI0A8AfShqNm6MB/view?usp=sharing)

---

## 🚀 Features

- **Disease detection**: 15 classes (10 tomato, 3 potato, 2 bell pepper, healthy leaves included), with a confidence score
- **"Is this a crop leaf?" check**: images that don't look like any training image are rejected instead of getting a random disease
- **Disease details**: description, symptoms, treatment and prevention for every class
- **Text-to-speech**: listen to the result (gTTS)
- **Translation**: Hindi, Bengali, Marathi, Bhojpuri, with speech for each
- **User accounts**: sign up / log in, passwords hashed with bcrypt

## 🌱 Supported classes

| Crop | Classes |
|------|---------|
| Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |
| Potato | Early Blight, Late Blight, Healthy |
| Bell Pepper | Bacterial Spot, Healthy |

---

## 🛠️ Run it locally

Needs **Python 3.9 - 3.11** (TensorFlow 2.13 does not support newer versions).

```bash
git clone https://github.com/Happy0936/CropSpectra-v2.git
cd CropSpectra-v2
python -m venv venv
# Windows:      venv\Scripts\activate
# Linux/macOS:  source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000, **sign up** for an account, log in, and go to **Predict**.

The first start downloads the MobileNetV2 ImageNet weights (~9 MB) and needs internet. Translation and speech also need internet.

### Environment variables

| Variable | Purpose |
|----------|---------|
| `SECRET_KEY` | Signs login sessions. **Set this in production.** If unset, a random key is made at start-up (users are logged out on restart). |
| `PORT` | Port to listen on (default 5000). |
| `FLASK_DEBUG` | Set to `1` for debug mode locally. Never in production. |

---

## 📂 Project structure

```
CropSpectra-v2/
├── app.py                  # Flask app: routes, prediction, TTS, translation
├── crop_disease_model.h5   # Trained classifier (MobileNetV2 + Dense layers)
├── train_features.pkl      # MobileNetV2 feature vectors of the training images (for the "is this a leaf?" check)
├── classes.json            # Model output index -> class name (17 entries, see below)
├── disease_info.json       # Description / symptoms / treatment / prevention per class
├── generate_classes.py     # Builds classes.json from a dataset folder
├── requirements.txt
├── Dockerfile              # Hugging Face Spaces / any Docker host
├── Procfile, runtime.txt   # Render / Heroku deployment
├── templates/              # HTML pages
└── static/                 # CSS; uploads/ and audio/ are created at runtime
```

`users.db`, `feedback.csv`, `static/uploads/` and `static/audio/` are created when the app runs and are git-ignored, because they hold user data.

---

## 🔧 What changed in v2

**Prediction fixes**
- The model has 17 outputs, but two "classes" were stray folders in the dataset directory (`.ipynb_checkpoints` and a nested `PlantVillage` copy). The app now masks them out, so the answer is always one of the 15 real classes. `generate_classes.py` now skips such folders, so a retrained model gets exactly 15 outputs.
- Treatment and prevention are lists. They were sent to speech and translation as Python list text (`['...', '...']`); they are now joined properly.
- The "not a valid crop image" result no longer shows `N`, `/`, `A` as list items.
- Shows a confidence percentage and readable class names (`Tomato - Early Blight` instead of `Tomato_Early_blight`).
- The image is preprocessed once and shared by both models.

**Security fixes**
- Removed the hardcoded `crop` / `crop` login that let anyone in.
- The session secret key comes from `SECRET_KEY` instead of the public `"supersecretkey"`.
- Uploads: file names are sanitised (`secure_filename`) and given a random prefix (no path tricks, no users overwriting each other's images); only image types are accepted; 8 MB size limit; unreadable images give a friendly error.
- Every speech request gets its own audio file, so users no longer hear each other's results. Old audio files are deleted after an hour.
- Prediction data is passed to JavaScript with `tojson`, so quotes in text can't break the page.
- Login gives the same message for an unknown user and a wrong password.
- Debug mode is off unless `FLASK_DEBUG=1`.

**Repo clean-up**
- Removed the committed `venv/` (about 2,100 files), the user database, feedback data, uploaded images and generated audio.
- Resolved leftover git merge-conflict markers in `static/style.css` and `generate_classes.py`.
- Removed unused dependencies (pandas, opencv, keras, libclang), the unused `train_labels.pkl`, and the stray `tempCodeRunnerFile.py`.
- Upload/audio folders are created at start-up, so the app also works under gunicorn.

## ☁️ Deployment (Hugging Face Spaces)

The app runs on a free **Docker Space** on Hugging Face (16 GB RAM, enough for TensorFlow). The `Dockerfile` and the settings block at the top of this README are all a Space needs:

1. Create a Space at https://huggingface.co/new-space with **SDK: Docker** (blank template).
2. In the Space's **Settings → Variables and secrets**, add a secret `SECRET_KEY` with a long random value.
3. Upload this folder to the Space (the `hf` tool handles the large model files):
   ```bash
   pip install -U huggingface_hub
   hf auth login                      # paste a token with write access
   hf upload <your-username>/<space-name> . . --repo-type space --exclude ".git/*"
   ```
   Hugging Face then builds the Docker image and starts the app (first build takes about 5-10 minutes).

Accounts and feedback are stored in files inside the container, so they are **reset whenever the Space restarts or rebuilds**. A free Space also sleeps after 48 hours without visitors and takes a minute to wake up.

Render's free tier (512 MB RAM) is too small for TensorFlow plus two MobileNetV2 models, so predictions fail there.

## 🙏 Acknowledgments

PlantVillage dataset · TensorFlow & Keras · Flask · gTTS · deep-translator

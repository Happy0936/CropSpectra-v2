import csv
import json
import re
import os
import secrets
import sqlite3
import time
import uuid

import threading

import bcrypt
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from deep_translator import GoogleTranslator, MyMemoryTranslator
from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from gtts import gTTS
from PIL import Image
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
# Set SECRET_KEY in the environment in production. Without it a random key is
# generated at start-up, which is safe but logs everyone out on each restart.
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB per upload

# On Hugging Face Spaces (which sets SPACE_ID) the app is shown inside an
# iframe on huggingface.co, so the login cookie must be allowed cross-site.
if os.environ.get("SPACE_ID"):
    app.config.update(SESSION_COOKIE_SAMESITE="None", SESSION_COOKIE_SECURE=True)

UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
AUDIO_DIR = os.path.join(BASE_DIR, "static", "audio")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
AUDIO_MAX_AGE_SECONDS = 60 * 60

DB_NAME = os.path.join(BASE_DIR, "users.db")
FEEDBACK_FILE = os.path.join(BASE_DIR, "feedback.csv")


@app.context_processor
def inject_user():
    return dict(user=session.get("user"), demo_enabled=DEMO_ENABLED)


# ---------------- DATABASE SETUP ----------------
def init_db():
    conn = sqlite3.connect(DB_NAME)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            username TEXT UNIQUE,
            email TEXT UNIQUE,
            password TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


# Shared demo account so visitors can try the app without signing up.
# It is an ordinary user (bcrypt-hashed password), re-created on every start
# because free hosting wipes users.db on restart. Set DEMO_LOGIN=0 to disable.
DEMO_USERNAME = "crop"
DEMO_PASSWORD = "crop"
DEMO_ENABLED = os.environ.get("DEMO_LOGIN", "1") != "0"


def ensure_demo_user():
    if not DEMO_ENABLED:
        return
    conn = sqlite3.connect(DB_NAME)
    if not conn.execute("SELECT 1 FROM users WHERE username=?", (DEMO_USERNAME,)).fetchone():
        hashed = bcrypt.hashpw(DEMO_PASSWORD.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        conn.execute(
            "INSERT INTO users (name, username, email, password) VALUES (?, ?, ?, ?)",
            ("Demo User", DEMO_USERNAME, "demo@cropspectra.local", hashed),
        )
        conn.commit()
    conn.close()


init_db()
ensure_demo_user()


# ---------------- LOAD ML MODELS ----------------
def load_json(name):
    with open(os.path.join(BASE_DIR, name), encoding="utf-8") as f:
        return json.load(f)


# crop_disease_model.tflite is crop_disease_model.h5 converted with
# tools/convert_to_tflite.py. It returns two outputs from one pass:
#   - the 17 class probabilities
#   - the 1280-number MobileNetV2 feature vector of the image, used for the
#     "is this a crop leaf at all?" check (the classifier's MobileNetV2 is the
#     frozen ImageNet model, so these are the same features as before).
# Using LiteRT instead of full TensorFlow keeps memory well under 512 MB.
interpreter = Interpreter(model_path=os.path.join(BASE_DIR, "crop_disease_model.tflite"), num_threads=1)
interpreter.allocate_tensors()
_input = interpreter.get_input_details()[0]
_outputs = {int(d["shape"][-1]): d["index"] for d in interpreter.get_output_details()}
interpreter_lock = threading.Lock()  # one interpreter, shared by gunicorn threads

class_names = load_json("classes.json")
disease_info = load_json("disease_info.json")
# Feature vectors of the 6,370 training images, already normalised to length 1
# (float16 to halve memory), so cosine similarity is a single matrix product.
train_features = np.load(os.path.join(BASE_DIR, "train_features.npy"))

# The model was trained with 17 output classes, but two of them are not crop
# classes: ".ipynb_checkpoints" and "PlantVillage" were stray folders in the
# dataset directory. They are masked out so the model can only ever answer
# with one of the 15 real crop/disease classes.
NON_CROP_CLASSES = {".ipynb_checkpoints", "PlantVillage"}
VALID_CLASS_MASK = np.array([name not in NON_CROP_CLASSES for name in class_names])

SIMILARITY_THRESHOLD = 0.6


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


DISPLAY_NAMES = {
    "Pepper__bell___Bacterial_spot": "Bell Pepper - Bacterial Spot",
    "Pepper__bell___healthy": "Bell Pepper - Healthy",
    "Potato___Early_blight": "Potato - Early Blight",
    "Potato___Late_blight": "Potato - Late Blight",
    "Potato___healthy": "Potato - Healthy",
    "Tomato_Bacterial_spot": "Tomato - Bacterial Spot",
    "Tomato_Early_blight": "Tomato - Early Blight",
    "Tomato_Late_blight": "Tomato - Late Blight",
    "Tomato_Leaf_Mold": "Tomato - Leaf Mold",
    "Tomato_Septoria_leaf_spot": "Tomato - Septoria Leaf Spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato - Spider Mites (Two-spotted)",
    "Tomato__Target_Spot": "Tomato - Target Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato - Yellow Leaf Curl Virus",
    "Tomato__Tomato_mosaic_virus": "Tomato - Mosaic Virus",
    "Tomato_healthy": "Tomato - Healthy",
}


def pretty_name(class_name):
    return DISPLAY_NAMES.get(class_name, class_name)


def load_image(filepath):
    """Read an image as a 1x224x224x3 batch scaled to [-1, 1] (MobileNetV2 preprocessing)."""
    with Image.open(filepath) as img:
        img = img.convert("RGB").resize((224, 224), Image.NEAREST)
        x = np.asarray(img, dtype=np.float32)
    return (x / 127.5 - 1.0)[np.newaxis]


def predict_image(filepath):
    batch = load_image(filepath)
    with interpreter_lock:
        interpreter.set_tensor(_input["index"], batch)
        interpreter.invoke()
        probs = interpreter.get_tensor(_outputs[len(class_names)])[0].copy()
        embedding = interpreter.get_tensor(_outputs[1280])[0].copy()

    probs = np.where(VALID_CLASS_MASK, probs, 0.0)
    probs = probs / probs.sum()
    index = int(np.argmax(probs))

    embedding = embedding / (np.linalg.norm(embedding) or 1.0)
    max_similarity = float(np.max(train_features @ embedding.astype(np.float16)))
    return class_names[index], float(probs[index]), max_similarity


def as_text(value):
    """Turn a string or a list of strings into one readable string."""
    if isinstance(value, (list, tuple)):
        return "; ".join(str(v) for v in value if v)
    return str(value or "")


def cleanup_old_audio():
    cutoff = time.time() - AUDIO_MAX_AGE_SECONDS
    for name in os.listdir(AUDIO_DIR):
        path = os.path.join(AUDIO_DIR, name)
        try:
            if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                os.remove(path)
        except OSError:
            pass


def make_speech(text, lang):
    cleanup_old_audio()
    filename = f"{uuid.uuid4().hex}.mp3"
    gTTS(text=text, lang=lang, slow=False).save(os.path.join(AUDIO_DIR, filename))
    return url_for("static", filename=f"audio/{filename}")


# ---------------- HOME PAGE ----------------
@app.route("/")
def index():
    return redirect(url_for("home"))


@app.route("/home")
def home():
    return render_template("home.html")


# ---------------- SIGNUP ----------------
@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form["name"].strip()
        username = request.form["username"].strip()
        email = request.form["email"].strip()
        password = request.form["password"]
        confirm_password = request.form["confirm_password"]

        if password != confirm_password:
            flash("Passwords do not match!", "error")
            return redirect(url_for("signup"))

        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM users WHERE username=? OR email=?", (username, email))
        if cursor.fetchone():
            flash("Username or Email already registered!", "error")
            conn.close()
            return redirect(url_for("signup"))

        hashed_pw = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        cursor.execute(
            "INSERT INTO users (name, username, email, password) VALUES (?, ?, ?, ?)",
            (name, username, email, hashed_pw),
        )
        conn.commit()
        conn.close()

        flash("Signup successful! Please login.", "success")
        return redirect(url_for("login"))

    return render_template("signup.html")


# ---------------- LOGIN ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username_email = request.form["username_email"].strip()
        password = request.form["password"]

        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT username, password FROM users WHERE username=? COLLATE NOCASE OR email=? COLLATE NOCASE",
            (username_email, username_email),
        )
        user = cursor.fetchone()
        conn.close()

        if user and bcrypt.checkpw(password.encode("utf-8"), user[1].encode("utf-8")):
            session.clear()
            session["user"] = user[0]
            flash(f"Welcome {user[0]}!", "success")
            return redirect(url_for("home"))

        # Same message whether the user exists or not, so accounts can't be probed.
        flash("Invalid username/email or password!", "error")
        return redirect(url_for("login"))

    return render_template("login.html")


# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("Logged out successfully!", "success")
    return redirect(url_for("login"))


# ---------------- FORGOT PASSWORD (placeholder) ----------------
@app.route("/forgot_password")
def forgot_password():
    flash("Password reset functionality is not implemented yet.", "error")
    return redirect(url_for("login"))


# ---------------- PREDICT PAGE ----------------
@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    if "user" not in session:
        flash("Please login first!", "error")
        return redirect(url_for("login"))

    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            flash("No file selected!", "error")
            return redirect(url_for("predict_page"))
        if not allowed_file(file.filename):
            flash("Please upload an image (jpg, jpeg, png, bmp or webp).", "error")
            return redirect(url_for("predict_page"))

        # Random prefix: users can't overwrite each other's files, and
        # secure_filename stops names like "../../app.py" escaping the folder.
        filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename) or 'upload.jpg'}"
        filepath = os.path.join(UPLOAD_DIR, filename)
        file.save(filepath)

        try:
            predicted_class, confidence, max_similarity = predict_image(filepath)
        except Exception as e:  # unreadable / corrupt image
            os.remove(filepath)
            print(f"Prediction error: {e}")
            flash("Could not read that image. Please try another file.", "error")
            return redirect(url_for("predict_page"))

        if max_similarity < SIMILARITY_THRESHOLD:
            prediction = "Not a valid crop image"
            description = "The uploaded image does not match any trained crop classes."
            symptoms, treatment, prevention = [], [], []
            confidence = None
        else:
            info = disease_info.get(predicted_class, {})
            prediction = pretty_name(predicted_class)
            description = info.get("description", "No description available.")
            symptoms = info.get("symptoms", [])
            treatment = info.get("treatment", [])
            prevention = info.get("prevention", [])

        return render_template(
            "predict.html",
            prediction=prediction,
            confidence=None if confidence is None else round(confidence * 100, 1),
            description=description,
            symptoms=symptoms,
            treatment=treatment,
            prevention=prevention,
            img_path=url_for("static", filename=f"uploads/{filename}"),
        )

    return render_template("predict.html")


# ---------------- TEXT TO SPEECH ----------------
def speech_text(data, labelled=True):
    parts = [
        ("Disease Prediction", data.get("prediction")),
        ("Description", data.get("description")),
        ("Symptoms", data.get("symptoms")),
        ("Treatment", data.get("treatment")),
        ("Prevention", data.get("prevention")),
    ]
    sentences = []
    for label, value in parts:
        text = as_text(value)
        if text:
            sentences.append(f"{label}: {text}." if labelled else f"{text}.")
    return " ".join(sentences)


@app.route("/text_to_speech", methods=["POST"])
def text_to_speech():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True) or {}
    try:
        return jsonify({"success": True, "audio_url": make_speech(speech_text(data), "en")})
    except Exception as e:
        print(f"TTS Error: {e}")
        return jsonify({"error": "Speech generation failed. Please try again."}), 500


# ---------------- TRANSLATE TEXT ----------------
SUPPORTED_LANGUAGES = {"hi", "bn", "mr", "bho"}


@app.route("/translate_text", methods=["POST"])
def translate_text():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True) or {}
    target_lang = data.get("target_lang", "hi")
    if target_lang not in SUPPORTED_LANGUAGES:
        return jsonify({"error": "Unsupported language."}), 400

    symptoms = [as_text(s) for s in data.get("symptoms") or []]
    fields = ["prediction", "description", "treatment", "prevention"]
    lines = [" ".join(as_text(data.get(k)).split()) for k in fields] + [" ".join(s.split()) for s in symptoms]

    try:
        result = translate_lines(lines, target_lang)
    except Exception as e:
        print(f"Translation Error: {e}")
        return jsonify({"error": "Translation service is busy right now. Please try again in a minute."}), 503

    translated = dict(zip(fields, result[:len(fields)]))
    translated["symptoms"] = result[len(fields):]
    return jsonify({"success": True, "translated": translated})


# Translations are cached in memory: disease texts are the same for every user,
# so each one only has to be translated once per language.
_translation_cache = {}
MYMEMORY_CODES = {"hi": "hi-IN", "bn": "bn-IN", "mr": "mr-IN", "bho": "bho-IN"}
MYMEMORY_MAX_CHARS = 450  # MyMemory accepts at most 500 characters per request
GOOGLE_RETRY_AFTER_SECONDS = 10 * 60
_google_blocked_until = 0.0


def _load_builtin_translations():
    """Ready-made translations of every fixed text the app shows (disease names,
    descriptions, symptoms, treatment, prevention), from translations/<lang>.json.
    Returns {lang: {english: translated}}. These need no network, so translation
    keeps working when the free online services block the server."""
    with open("disease_info.json", encoding="utf-8") as f:
        english = json.load(f)
    tables = {}
    for lang in SUPPORTED_LANGUAGES:
        path = os.path.join("translations", f"{lang}.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            tr = json.load(f)
        table = {" ".join(k.split()): v for k, v in tr.get("ui", {}).items()}
        for cls, name in tr.get("names", {}).items():
            if cls in DISPLAY_NAMES:
                table[DISPLAY_NAMES[cls]] = name
        for cls, info in tr.get("diseases", {}).items():
            src = english.get(cls) or {}
            if src.get("description") and info.get("description"):
                table[" ".join(src["description"].split())] = info["description"]
            for key in ("symptoms", "treatment", "prevention"):
                for en, out in zip(src.get(key) or [], info.get(key) or []):
                    table[" ".join(en.split())] = out
        tables[lang] = table
    return tables


BUILTIN_TRANSLATIONS = _load_builtin_translations()


def _builtin_lookup(line, target_lang):
    table = BUILTIN_TRANSLATIONS.get(target_lang) or {}
    if line in table:
        return table[line]
    # Lists arrive joined with "; " (see as_text). Items can contain "; " too,
    # so take the longest known item at each position.
    out, rest = [], line
    while rest:
        match = None
        for i in range(len(rest), 0, -1):
            if (i == len(rest) or rest.startswith("; ", i)) and rest[:i] in table:
                match = i
                break
        if match is None:
            return None
        out.append(table[rest[:match]])
        rest = rest[match + 2:]
    return "; ".join(out)


def translate_lines(lines, target_lang):
    """Translate a list of English strings. Uses the built-in translations first,
    then Google; if Google refuses (it often rate-limits cloud servers), falls back
    to the MyMemory API."""
    for line in lines:
        if line and (target_lang, line) not in _translation_cache:
            out = _builtin_lookup(line, target_lang)
            if out is not None:
                _translation_cache[(target_lang, line)] = out
    todo = [line for line in dict.fromkeys(lines) if line and (target_lang, line) not in _translation_cache]
    if todo:
        global _google_blocked_until
        done = None
        if time.time() >= _google_blocked_until:
            try:
                done = _translate_google(todo, target_lang)
            except Exception as e:
                # Google refused: don't waste time on it again for a while.
                _google_blocked_until = time.time() + GOOGLE_RETRY_AFTER_SECONDS
                print(f"Google Translate failed ({type(e).__name__}), using MyMemory")
        if done is None:
            done = _translate_mymemory(todo, target_lang)
        for src, out in zip(todo, done):
            _translation_cache[(target_lang, src)] = out
    return [_translation_cache.get((target_lang, line), "") if line else "" for line in lines]


def _translate_google(lines, target_lang):
    translator = GoogleTranslator(source="en", target=target_lang)
    # One request, one item per line: Google allows only ~5 requests per second.
    result = translator.translate("\n".join(lines)).split("\n")
    if len(result) != len(lines):  # line structure lost: translate one by one
        result = []
        for line in lines:
            result.append(translator.translate(line))
            time.sleep(0.25)
    return [out.strip() for out in result]


def _split_for_mymemory(text):
    """Split text into pieces under MyMemory's length limit, at sentence ends where possible."""
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.;!?])\s+", text):
        while len(sentence) > MYMEMORY_MAX_CHARS:  # very long sentence: cut at a space
            cut = sentence.rfind(" ", 0, MYMEMORY_MAX_CHARS)
            cut = cut if cut > 0 else MYMEMORY_MAX_CHARS
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > MYMEMORY_MAX_CHARS:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _translate_mymemory(lines, target_lang):
    # Optional: set MYMEMORY_EMAIL to raise MyMemory's free limit from 5,000 to 50,000 characters a day.
    translator = MyMemoryTranslator(
        source="en-GB", target=MYMEMORY_CODES[target_lang], email=os.environ.get("MYMEMORY_EMAIL") or None
    )
    result = []
    for line in lines:
        parts = []
        for piece in _split_for_mymemory(line):
            out = translator.translate(piece) or ""
            if "MYMEMORY WARNING" in out.upper():  # daily free quota used up
                raise RuntimeError("MyMemory daily limit reached")
            parts.append(out.strip())
        result.append(" ".join(parts))
    return result


# ---------------- TRANSLATED TEXT TO SPEECH ----------------
@app.route("/translated_speech", methods=["POST"])
def translated_speech():
    if "user" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True) or {}
    # gTTS has no Bhojpuri voice, so Bhojpuri text is read with the Hindi voice.
    lang_map = {"hi": "hi", "bn": "bn", "mr": "mr", "bho": "hi"}
    speech_lang = lang_map.get(data.get("target_lang"), "hi")

    try:
        audio_url = make_speech(speech_text(data, labelled=False), speech_lang)
        return jsonify({"success": True, "audio_url": audio_url})
    except Exception as e:
        print(f"TTS Error: {e}")
        return jsonify({"error": "Speech generation failed. Please try again."}), 500


# ---------------- EXTRA PAGES ----------------
@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/blogs")
def blogs():
    return render_template("blogs.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


# ---------------- FEEDBACK SUBMIT ----------------
@app.route("/submit_feedback", methods=["POST"])
def submit_feedback():
    row = [request.form.get(k, "").strip() for k in ("name", "email", "subject", "message")]
    with open(FEEDBACK_FILE, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)

    flash("Your message has been sent successfully! ✅", "success")
    return redirect(url_for("contact"))


@app.errorhandler(413)
def too_large(_):
    flash("That file is too large. The limit is 8 MB.", "error")
    return redirect(url_for("predict_page"))


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")

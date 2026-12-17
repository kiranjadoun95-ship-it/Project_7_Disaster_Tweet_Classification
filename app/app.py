
import re
import os
import sys
import html
import pickle
import unicodedata

from pathlib import Path

from flask import (
    Flask,
    request,
    jsonify,
    render_template
)

# ============================================================
# APPLICATION AND MODEL CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "disaster_tweet_classifier.pkl"
)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Saved model file not found: {MODEL_PATH}"
    )
def threshold_logistic_tokenizer(text):
    return re.findall(
        r"(?<![a-z0-9-])[a-z]+(?:'[a-z]+)*(?![a-z0-9-])",
        str(text).lower()
    )
setattr(
    sys.modules["__main__"],
    "threshold_logistic_tokenizer",
    threshold_logistic_tokenizer
)

with open(MODEL_PATH, "rb") as file:
    MODEL_BUNDLE = pickle.load(file)

MODEL = MODEL_BUNDLE["model"]

THRESHOLD = float(
    MODEL_BUNDLE["threshold"]
)

CLASS_LABELS = MODEL_BUNDLE["class_labels"]

MODEL_NAME = MODEL_BUNDLE["model_name"]

if not 0 <= THRESHOLD <= 1:
    raise ValueError(
        "Invalid classification threshold."
    )

if set(MODEL.classes_) != {0, 1}:
    raise ValueError(
        "Model must contain binary classes 0 and 1."
    )

DISASTER_INDEX = list(MODEL.classes_).index(1)

# ============================================================
# INITIALIZE FLASK
# ============================================================

app = Flask(__name__)

# ============================================================
# DATASET-ALIGNED TEXT CLEANING
# ============================================================

def clean_tweet_text(text):
    """
    Apply the cleaning operations used for the
    project's cleaned_text dataset column.

    Operations:
    1. Decode HTML entities.
    2. Remove URLs.
    3. Remove user mentions.
    4. Remove the hashtag symbol but retain its word.
    5. Normalize Unicode.
    6. Convert text to lowercase.
    7. Normalize extra whitespace.

    Stopword removal, stemming and lemmatization
    are intentionally not applied because the
    final model was trained on cleaned_text.
    """

    if not isinstance(text, str):
        return ""

    # Decode HTML entities
    text = html.unescape(text)

    # Remove URLs
    text = re.sub(
        r"(https?://\S+|www\.\S+)",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Remove user mentions
    text = re.sub(
        r"@\w+",
        " ",
        text
    )

    # Remove # while retaining hashtag words
    text = text.replace("#", "")

    # Unicode normalization
    text = unicodedata.normalize(
        "NFC",
        text
    )

    # Lowercase
    text = text.lower()

    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text

# ============================================================
# HOME ROUTE
# ============================================================

@app.route("/", methods=["GET"])
def home():

    return render_template("index.html")

# ============================================================
# PREDICTION ROUTE
# ============================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Accept JSON requests and HTML form submissions
        payload = request.get_json(silent=True) or {}

        tweet_text = (
            request.form.get("tweet_text")
            or payload.get("tweet_text", "")
        )

        # Validate input type
        if not isinstance(tweet_text, str):

            return jsonify({
                "success": False,
                "error": "Tweet text must be a string."
            }), 400

        if not tweet_text.strip():

            return jsonify({
                "success": False,
                "error": "Please enter a tweet."
            }), 400

        # Apply dataset-aligned cleaning
        cleaned_text = clean_tweet_text(tweet_text)

        if not cleaned_text:

            return jsonify({
                "success": False,
                "error": "Tweet contains no usable text."
            }), 400

        if not re.search(r"[a-z]", cleaned_text):

            return jsonify({
                "success": False,
                "error": "Please enter a tweet containing valid text."
            }), 400

        # Generate model probabilities
        probabilities = MODEL.predict_proba(
            [cleaned_text]
        )[0]

        disaster_probability = float(
            probabilities[DISASTER_INDEX]
        )

        # Apply saved optimized threshold
        predicted_class = int(
            disaster_probability >= THRESHOLD
        )

        prediction_label = CLASS_LABELS[
            predicted_class
        ]

        # Return prediction response
        return jsonify({

            "success": True,

            "model_name": MODEL_NAME,

            "original_tweet": tweet_text,

            "cleaned_tweet": cleaned_text,

            "prediction": predicted_class,

            "prediction_label": prediction_label,

            "disaster_probability": round(
                disaster_probability,
                6
            ),

            "disaster_probability_percent": round(
                disaster_probability * 100,
                2
            ),

            "threshold": THRESHOLD

        }), 200

    except Exception:

        app.logger.exception(
            "Unexpected error during tweet prediction."
        )

        return jsonify({
            "success": False,
            "error": "An unexpected prediction error occurred."
        }), 500

# ============================================================
# RUN DEVELOPMENT SERVER
# ============================================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
    

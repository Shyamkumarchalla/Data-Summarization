"""
Multilingual Text Summarizer — Flask Application
Supports English, Hindi, Telugu with automatic translation pipeline.

Run:
    pip install flask requests langdetect deep-translator
    python app.py
"""

import os
import logging
import requests
from flask import Flask, render_template, request
from langdetect import detect, LangDetectException
from deep_translator import GoogleTranslator

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = Flask(__name__)

# ---------------------------------------------------------------------------
# Config  ← paste your key here OR export HF_API_KEY=hf_... in your terminal
# ---------------------------------------------------------------------------
HF_API_KEY = os.environ.get("HF_API_KEY", os.getenv("HF_TOKEN"))
HF_API_URL = (
    "https://router.huggingface.co/hf-inference/models/facebook/bart-large-cnn"
)
HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}

MAX_CHUNK       = 900       # BART safe byte window (~900 chars ≈ 180 tokens)
MAX_PAYLOAD     = 100_000   # hard limit — avoids sending giant files
REQUEST_TIMEOUT = 30        # seconds

SUPPORTED_LANGS = {"en", "hi", "te"}
LANG_NAMES      = {"en": "English", "hi": "Hindi", "te": "Telugu"}


# ---------------------------------------------------------------------------
# Helper — safe integer parser
# ---------------------------------------------------------------------------
def _safe_int(value, *, default: int, lo: int, hi: int) -> int:
    """
    BUG FIXED: the original code used int(request.form["minimumLength"])
    which throws ValueError/KeyError when the field is blank or missing.
    This helper clamps the value and falls back to *default* safely.
    """
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Helper — language detection
# ---------------------------------------------------------------------------
def detect_language(text: str) -> str:
    """
    Returns an ISO 639-1 code.  Anything outside SUPPORTED_LANGS maps to
    'en' so the pipeline always has a valid source/target pair.
    """
    try:
        code = detect(text)
        return code if code in SUPPORTED_LANGS else "en"
    except LangDetectException:
        logger.warning("Language detection failed — defaulting to English.")
        return "en"


# ---------------------------------------------------------------------------
# Helper — translation
# ---------------------------------------------------------------------------
def translate_text(text: str, source: str, target: str) -> str:
    """
    BUG FIXED: the original `translate` library silently truncated text at
    500 characters and gave wrong results for Telugu/Hindi.

    deep-translator wraps Google Translate properly with a 5 000-char limit
    per call.  We chunk on sentence boundaries and reassemble the result.
    Fails gracefully — returns original text if anything goes wrong.
    """
    if source == target:
        return text

    # Build sentence-boundary chunks that stay under 4 500 chars
    sentences = text.replace("\n", " ").split(". ")
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) + 2 < 4500:
            current += sentence + ". "
        else:
            if current:
                chunks.append(current.strip())
            current = sentence + ". "
    if current:
        chunks.append(current.strip())

    translated_parts: list[str] = []
    for chunk in chunks:
        try:
            result = GoogleTranslator(source=source, target=target).translate(chunk)
            translated_parts.append(result if result else chunk)
        except Exception as exc:
            logger.error("Translation chunk failed (%s->%s): %s", source, target, exc)
            translated_parts.append(chunk)   # keep original on failure

    return " ".join(translated_parts)


# ---------------------------------------------------------------------------
# Helper — single reusable HF API call
# ---------------------------------------------------------------------------
def call_hf_summarize(text: str, min_len: int, max_len: int = 400) -> str:
    """
    BUG FIXED: the original code defined query() as a closure inside two
    separate routes (summarize + docsummarize) with *different* API keys,
    causing one route to fail silently.  This single function is used by
    every route.

    BUG FIXED: the original code did response.json()[0]["summary_text"]
    with no checks.  When HF is cold-starting it returns:
        {"error": "Model is currently loading"}
    which is a dict, not a list — causing an unhandled TypeError crash.
    We detect that case here and raise a friendly error instead.
    """
    if not text or not text.strip():
        raise ValueError("Input text is empty.")
    if len(text) > MAX_PAYLOAD:
        raise ValueError("Input is too large (max 100 KB per request).")

    payload = {
        "inputs": text,
        "parameters": {"min_length": min_len, "max_length": max_len},
    }

    try:
        resp = requests.post(
            HF_API_URL, headers=HEADERS, json=payload, timeout=REQUEST_TIMEOUT
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.Timeout:
        raise ValueError("The summarization API timed out — please try again in a moment.")
    except requests.exceptions.RequestException as exc:
        raise ValueError(f"Network error reaching summarization API: {exc}")

    # Validate shape before indexing
    if isinstance(data, dict) and "error" in data:
        raise ValueError(f"HF API error: {data['error']}")
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("Unexpected response format from summarization API.")

    summary = data[0].get("summary_text", "").strip()
    if not summary:
        raise ValueError("Summarization returned an empty result.")
    return summary


# ---------------------------------------------------------------------------
# Helper — chunked summarization for long documents
# ---------------------------------------------------------------------------
def chunk_and_summarize(text: str, min_len: int) -> str:
    """
    BUG FIXED: the original /docsummarize route sent the entire file as one
    payload.  BART has a ~1 024-token context window; anything longer gets
    silently truncated or causes an API error.

    Strategy:
      1. Split into MAX_CHUNK-sized pieces.
      2. Summarize each piece (short limit: 30-150 words).
      3. Join chunk summaries and do one final condensation pass.
    """
    if len(text) <= MAX_CHUNK:
        return call_hf_summarize(text, min_len)

    chunks = [text[i : i + MAX_CHUNK] for i in range(0, len(text), MAX_CHUNK)]
    logger.info("Large input — splitting into %d chunks.", len(chunks))

    chunk_summaries: list[str] = []
    for idx, chunk in enumerate(chunks):
        try:
            s = call_hf_summarize(chunk, min_len=30, max_len=150)
            chunk_summaries.append(s)
        except ValueError as exc:
            logger.warning("Chunk %d/%d failed: %s", idx + 1, len(chunks), exc)

    if not chunk_summaries:
        raise ValueError("Summarization failed for every chunk of the document.")

    combined = " ".join(chunk_summaries)
    return call_hf_summarize(combined, min_len=min_len)


# ---------------------------------------------------------------------------
# Core pipeline — multilingual summarization
# ---------------------------------------------------------------------------
def multilingual_summarize(raw_text: str, min_len: int) -> dict:
    """
    BUG FIXED: Telugu and Hindi text was sent directly to BART which only
    understands English — producing garbage output or API errors.

    Pipeline:
        raw text
          -> detect language
          -> translate to English   (skipped when already English)
          -> chunk + summarize
          -> translate back         (skipped when already English)
          -> return summary + metadata
    """
    detected  = detect_language(raw_text)
    lang_name = LANG_NAMES.get(detected, detected.upper())
    logger.info("Detected language: %s (%s)", detected, lang_name)

    # Step 1 — translate input to English if necessary
    if detected != "en":
        logger.info("Translating %s -> English before summarization.", lang_name)
        english_text = translate_text(raw_text, source=detected, target="en")
    else:
        english_text = raw_text

    # Step 2 — summarize (chunked for long documents)
    english_summary = chunk_and_summarize(english_text, min_len)

    # Step 3 — translate summary back to the original language
    if detected != "en":
        logger.info("Translating summary back to %s.", lang_name)
        final_summary = translate_text(english_summary, source="en", target=detected)
    else:
        final_summary = english_summary

    return {
        "summary":       final_summary,
        "detected_lang": detected,
        "lang_name":     lang_name,
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index():
    return render_template("home.html")


@app.route("/summarize", methods=["GET", "POST"])
def summarize():
    if request.method == "GET":
        return render_template("index.html")

    raw_text = request.form.get("article", "").strip()
    min_len  = _safe_int(request.form.get("minimumLength"), default=50, lo=10, hi=200)

    if not raw_text:
        return render_template("index.html",
                               error="Please enter some text to summarize.")

    try:
        result = multilingual_summarize(raw_text, min_len)
        return render_template(
            "index.html",
            result=result["summary"],
            given_text=raw_text,
            lang_name=result["lang_name"],
        )
    except ValueError as exc:
        logger.error("Summarize error: %s", exc)
        return render_template("index.html", error=str(exc), given_text=raw_text)


@app.route("/docsummarize", methods=["GET", "POST"])
def docsummarize():
    if request.method == "GET":
        return render_template("doc.html")

    # BUG FIXED: original returned bare strings like 'No file part' —
    # these bypassed templates entirely and showed raw text in the browser.
    if "file" not in request.files:
        return render_template("doc.html", error="No file was attached.")
    file = request.files["file"]
    if file.filename == "":
        return render_template("doc.html", error="No file was selected.")

    # BUG FIXED: original had no UnicodeDecodeError handling — binary files
    # caused an unhandled 500 crash.
    try:
        file_content = file.read().decode("utf-8")
    except UnicodeDecodeError:
        return render_template(
            "doc.html",
            error="Could not read the file as text. Please upload a plain .txt file.",
        )

    if not file_content.strip():
        return render_template("doc.html", error="The uploaded file is empty.")

    min_len = _safe_int(request.form.get("minimumLength"), default=50, lo=10, hi=200)

    try:
        result = multilingual_summarize(file_content, min_len)
        return render_template(
            "doc.html",
            result=result["summary"],
            given_text=file.filename,   # BUG FIXED: original passed the file
            lang_name=result["lang_name"],  # object — templates can't render it
        )
    except ValueError as exc:
        logger.error("Doc summarize error: %s", exc)
        return render_template("doc.html", error=str(exc))


@app.route("/translate", methods=["GET", "POST"])
def translate():
    """Standalone translation: English <-> Hindi <-> Telugu."""
    if request.method == "GET":
        return render_template("index.html")

    text   = request.form.get("article2", "").strip()
    button = request.form.get("button", "")

    if not text:
        return render_template("index.html",
                               error="Please enter text before clicking translate.")

    target_map = {"button1": "te", "button2": "en", "button3": "hi"}
    target = target_map.get(button)
    if not target:
        return render_template("index.html",
                               error="Unknown translation target — use one of the three buttons.")

    source = detect_language(text)

    if source == target:
        return render_template(
            "index.html",
            result=text,
            info=f"Text is already in {LANG_NAMES.get(target, target)}.",
        )

    translated = translate_text(text, source=source, target=target)
    return render_template("index.html", result=translated)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if not HF_API_KEY:
        logger.warning("HF_API_KEY is not set — summarization will fail.")
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode)






# real code









# from flask import Flask,render_template,url_for,request
# import requests
# from translate import Translator
# from langdetect import detect

# app=Flask(__name__)
# @app.route("/",methods=["GET","POST"])
# def Index():
#     return render_template("home.html")

# # Given text summarization
# @app.route('/summarize',methods=["GET","POST"])
# def summarize():
#     if request.method=="POST":
#         API_URL="https://router.huggingface.co/hf-inference/models/facebook/bart-large-cnn"
#         headers = {"Authorization": os.getenv("HF_TOKEN")}

#         data=request.form["article"]
#         def query(payload):
#             response = requests.post(API_URL, headers=headers, json=payload)
#             return response.json()

#         minimumLength=int(request.form["minimumLength"])
#         maximumLength=400
#         output = query({
#             "inputs": data,
#             "parameters":{"min_length":minimumLength,"max_length":maximumLength},
#         })[0]
#         return render_template("index.html",result=output["summary_text"],given_text=data)
#     else:
#         return render_template("index.html")

# # Uploaded text document summarization
# @app.route('/docsummarize', methods=["GET",'POST'])
# def docsummarize():
#     if request.method=="POST":
#         if 'file' not in request.files:
#             return 'No file part'
#         file = request.files['file']
#         if file.filename == '':
#             return 'No selected file'
        
#         file_content = file.read().decode('utf-8')
#         # Here you can further process the file content
#         API_URL="https://api-inference.huggingface.co/models/facebook/bart-large-cnn"
#         headers = {"Authorization": os.getenv("HF_TOKEN")}

#         data=file_content
#         def query(payload):
#             response = requests.post(API_URL, headers=headers, json=payload)
#             return response.json()

#         minimumLength=int(request.form["minimumLength"])
#         maximumLength=400
#         output = query({
#             "inputs": data,
#             "parameters":{"min_length":minimumLength,"max_length":maximumLength},
#         })[0]
#         return render_template("doc.html",result=output["summary_text"],given_text=file)
#     else:
#         return render_template("doc.html")

# # Translating the summarizerd text in Telugu
# @app.route('/translate',methods=["GET","POST"])
# def translate():
#     if request.method=="POST":
#         l1=""
#         l2=""
#         text=request.form["article2"]
#         if 'button' in request.form:
#             button_clicked = request.form['button']
#             l1 = detect(text)
#             if button_clicked == 'button1':
#                 l2='te'
#             elif button_clicked == 'button2':
#                 l2='en'
#             elif button_clicked == 'button3':
#                 l2='hi'
#         if(l1==l2):
#                 return render_template("index.html",result="The summarized text is already in the same language") 
#         def translate_text(text):
#             translator = Translator(to_lang=l2, from_lang=l1)
#             translation = translator.translate(text)
#             return translation
        
        
#         # Split text into chunks of 500 characters or less
#         chunk_size = 500
#         chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

#         # Translate each chunk and concatenate the translations
#         translated_text = ""
#         for chunk in chunks:
#             translated_chunk = translate_text(chunk)
#             translated_text += translated_chunk + " "
#         return render_template("index.html",result=translated_text)
#     else:
#         return render_template("index.html")



# if __name__ == '__main__':
#     app.debug=True
#     app.run()
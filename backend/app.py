import os
import traceback
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv

# load .env located next to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Flask setup
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend"))
app = Flask(__name__, static_folder=None)
CORS(app)

# Serve frontend index and other static files
@app.route("/", methods=["GET"])
def index():
    return send_from_directory(FRONTEND_DIR, "Index.html")

@app.route("/<path:filename>", methods=["GET"])
def frontend_static(filename):
    return send_from_directory(FRONTEND_DIR, filename)

# Load HF token
hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    raise RuntimeError("HF_TOKEN missing in backend/.env (add a line: HF_TOKEN=hf_xxx...)")

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=hf_token
)

# Chat endpoint: accepts JSON or form-data (and optional files)
@app.route("/chat", methods=["POST"])
def chat():
    try:
        # Accept JSON or form-data
        data = request.get_json(silent=True) or {}
        user_message = (data.get("message") or request.form.get("message") or "").strip()
        files = request.files.getlist("files") if request.files else []

        print("MESSAGE:", repr(user_message))
        print("FILES:", [f.filename for f in files])

        if not user_message and not files:
            return jsonify({"reply": "No message or files received"}), 400

        # Call model (text-only example)
        completion = client.chat.completions.create(
            model="meta-llama/Llama-3.1-8B-Instruct:novita",
            messages=[{"role": "user", "content": user_message or " "}],
        )

        reply = completion.choices[0].message.content
        return jsonify({"reply": reply})

    except Exception:
        print("BACKEND ERROR:")
        traceback.print_exc()
        return jsonify({"reply": "Server error"}), 500

if __name__ == "__main__":
    print("Server running at: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=True)

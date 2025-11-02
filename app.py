from flask import Flask, request, jsonify, send_from_directory
from model import recommend
import os

app = Flask(__name__, static_folder="static", static_url_path="/static")

@app.route("/recommend", methods=["POST"])
def get_recommendations():
    data = request.get_json() or {}
    song = data.get("song", "").strip()
    if not song:
        return jsonify({"error":"Please provide 'song' in JSON body"}), 400
    result = recommend(song, num_recommendations=int(data.get("num",5)))
    return jsonify(result)

# simple static index
@app.route("/")
def index():
    return send_from_directory("static", "index.html")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
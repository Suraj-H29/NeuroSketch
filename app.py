"""Local-only Flask interface for NeuroSketch. Run with python app.py."""

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from inference import WEIGHTS, load_weights, predict, preprocess

from laboratory import STAGES, compare, load_comparison

CANVAS_SIZE = 320
PLOTS = {
    "training_results.png": "improved-training-curves.png",
    "prediction_results.png": "improved-test-predictions.png",
}


def create_app(weights_path=WEIGHTS, baseline_path=STAGES[1].checkpoint):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = CANVAS_SIZE ** 2
    try:
        weights = load_weights(weights_path)
        error = None
    except RuntimeError as exc:
        app.logger.error("%s", exc)
        error = ("Model unavailable. Restore the trained file at "
                 "data/neurosketch_weights.npz and restart the server.")

    comparison_error = error
    if not error:
        try:
            models = load_comparison(weights, baseline_path)
        except RuntimeError as exc:
            app.logger.error("%s", exc)
            comparison_error = "Restore data/baseline_weights.npz and restart Flask to compare models."

    @app.context_processor
    def metadata():
        return dict(stages=STAGES, labels=tuple(range(10)), hidden_size=128)

    @app.get("/compare")
    @app.get("/")
    def playground():
        return render_template("index.html", error=error, size=CANVAS_SIZE,
                               comparing=request.path == "/compare", comparison_error=comparison_error)

    @app.get("/report")
    def report():
        return render_template("report.html", error=error)

    @app.get("/plots/<name>")
    def plot(name):
        if name not in PLOTS:
            return "Unknown plot", 404
        return send_from_directory(app.root_path + "/docs/experiments", PLOTS[name])

    @app.errorhandler(413)
    def too_large(_exc):
        return jsonify(error="Drawing exceeds the canvas size."), 413

    @app.post("/api/compare")
    @app.post("/api/predict")
    def classify():
        comparing = request.path == "/api/compare"
        unavailable = comparison_error if comparing else error
        if unavailable:
            return jsonify(error=unavailable), 503
        if request.mimetype != "application/octet-stream":
            return jsonify(error="Expected a binary grayscale drawing."), 415
        # One byte per pixel, row-major. Never decode user-supplied image files.
        data = request.get_data()
        if len(data) != CANVAS_SIZE ** 2:
            return jsonify(error=f"Expected a {CANVAS_SIZE} × {CANVAS_SIZE} drawing."), 400
        mask = np.frombuffer(data, dtype=np.uint8).reshape(CANVAS_SIZE, CANVAS_SIZE)
        inputs = preprocess(mask)
        if inputs is None:
            return jsonify(digit=None)
        if comparing:
            return jsonify(compare(inputs, models))
        return jsonify(predict(inputs, weights))

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5050)

import os
import io
import base64
import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = Flask(__name__)


def read_image(file_storage):
    img = Image.open(file_storage.stream).convert("RGB")
    return np.array(img) 


def image_to_base64(img):
    ok, buffer = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Encode image failed")
    return base64.b64encode(buffer).decode("utf-8")


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def plot_histogram_gray(img_gray, title="Histogram"):
    hist, _ = np.histogram(img_gray.flatten(), 256, [0, 256])
    fig = plt.figure(figsize=(5, 3))
    plt.bar(np.arange(256), hist, width=1.0)
    plt.xlim(0, 255)
    plt.title(title)
    plt.xlabel("Intensity")
    plt.ylabel("Count")
    return fig_to_base64(fig)


def plot_piecewise_curve(r1, s1, r2, s2):
    x = np.arange(256, dtype=np.float32)
    y = np.zeros_like(x)

    if r1 != 0:
        y[: r1 + 1] = (s1 / r1) * x[: r1 + 1]
    else:
        y[:1] = 0

    if r2 != r1:
        idx = slice(r1, r2 + 1)
        y[idx] = ((s2 - s1) / (r2 - r1)) * (x[idx] - r1) + s1
    else:
        y[r1 : r2 + 1] = s1

    if r2 != 255:
        idx = slice(r2, 256)
        y[idx] = ((255 - s2) / (255 - r2)) * (x[idx] - r2) + s2
    else:
        y[255] = s2

    y = np.clip(y, 0, 255)
    fig = plt.figure(figsize=(4.5, 4))
    plt.plot(x, y)
    plt.title(f"Piecewise mapping\n(r1={r1},s1={s1})→(r2={r2},s2={s2})")
    plt.xlabel("Input (r)")
    plt.ylabel("Output (s)")
    plt.xlim(0, 255)
    plt.ylim(0, 255)
    plt.grid(True, linewidth=0.3)
    return fig_to_base64(fig)


def negative_image(img):
    return 255 - img


def log_transformation(img):
    if img.ndim == 3:
        out = np.empty_like(img)
        for c in range(3):
            out[..., c] = log_transformation(img[..., c])
        return out
    img_float = img.astype(np.float32) + 1.0
    c = 255.0 / np.log(1.0 + np.max(img_float))
    log_img = c * np.log(img_float)
    return np.uint8(np.clip(log_img, 0, 255))


def gamma_correction(img, gamma=1.0):
    if img.ndim == 3:
        out = np.empty_like(img)
        for c in range(3):
            out[..., c] = gamma_correction(img[..., c], gamma)
        return out
    img_float = img.astype(np.float32) / 255.0
    gamma_img = np.power(img_float, gamma)
    return np.uint8(np.clip(gamma_img * 255.0, 0, 255))


def histogram_equalization(img_gray):
    hist, _ = np.histogram(img_gray.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    if cdf[-1] == 0:
        return img_gray
    cdf_norm = cdf * 255.0 / cdf[-1]
    img_eq = np.interp(img_gray.flatten(), np.arange(256), cdf_norm)
    return img_eq.reshape(img_gray.shape).astype(np.uint8)


def adaptive_histogram_equalization(img, clip_limit=2.0, tile_grid_size=(8, 8)):
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size)
    )
    if img.ndim == 2:
        return clahe.apply(img)
    channels = cv2.split(img)
    out = [clahe.apply(ch) for ch in channels]
    return cv2.merge(out)


def piecewise_linear_numpy(img, r1, s1, r2, s2):
    img = img.astype(np.float32)
    out = np.zeros_like(img)
    m1 = img <= r1
    m2 = (img > r1) & (img <= r2)
    m3 = img > r2
    out[m1] = (s1 / r1) * img[m1] if r1 != 0 else 0
    out[m2] = ((s2 - s1) / (r2 - r1)) * (img[m2] - r1) + s1 if r2 != r1 else s1
    out[m3] = ((255 - s2) / (255 - r2)) * (img[m3] - r2) + s2 if r2 != 255 else s2
    return np.clip(out, 0, 255).astype(np.uint8)


def define_points_manual():
    return 70, 30, 140, 200


def define_points_minmax(img_gray):
    flat = img_gray.flatten().astype(np.int32)
    r_min, r_max = int(np.min(flat)), int(np.max(flat))
    r1 = r_min + (r_max - r_min) // 3
    r2 = r_min + 2 * (r_max - r_min) // 3
    s1, s2 = int(0.25 * 255), int(0.75 * 255)
    return r1, s1, r2, s2


def define_points_percentile(img_gray):
    flat = img_gray.flatten()
    r1 = int(np.percentile(flat, 25))
    r2 = int(np.percentile(flat, 75))
    s1, s2 = int(0.25 * 255), int(0.75 * 255)
    return r1, s1, r2, s2


def define_points_mean_std(img_gray):
    flat = img_gray.flatten().astype(np.float32)
    mean, std = float(np.mean(flat)), float(np.std(flat))
    r1 = max(0, int(mean - std))
    r2 = min(255, int(mean + std))
    s1, s2 = int(0.25 * 255), int(0.75 * 255)
    return r1, s1, r2, s2


def median_filter(img_gray, ksize=3):
    return cv2.medianBlur(img_gray, int(ksize) | 1)


def to_binary(img_gray, thresh=128):
    return cv2.threshold(img_gray, int(thresh), 255, cv2.THRESH_BINARY)[1]


def pipeline_lp(gray, gamma=0.5, clip=2.0, tiles=(8, 8), thresh=128):
    blur = median_filter(gray, 3)
    light = gamma_correction(blur, float(gamma))
    clahe = adaptive_histogram_equalization(light, clip, tiles)
    binary = to_binary(clahe, thresh)
    return binary


def pipeline_gis(rgb):
    log_img = log_transformation(rgb)
    ycrcb = cv2.cvtColor(log_img, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_he = cv2.equalizeHist(y)
    r1, s1, r2, s2 = define_points_mean_std(y_he)
    y_pw = piecewise_linear_numpy(y_he, r1, s1, r2, s2)
    return cv2.cvtColor(cv2.merge([y_pw, cr, cb]), cv2.COLOR_YCrCb2RGB)


def pipeline_medical(gray):
    return adaptive_histogram_equalization(gray, clip_limit=5.0, tile_grid_size=(8, 8))


def pipeline_brighten(gray):
    light = gamma_correction(gray, 0.5)
    return adaptive_histogram_equalization(light, clip_limit=4.0, tile_grid_size=(8, 8))


APP_DIR = os.path.dirname(os.path.abspath(__file__))


@app.route("/", methods=["GET"])
def serve_index():
    return send_from_directory(APP_DIR, "Model_01.html")


@app.route("/<path:filename>")
def serve_static(filename):
    path = os.path.join(APP_DIR, filename)
    if os.path.isfile(path):
        return send_from_directory(APP_DIR, filename)
    return jsonify({"error": "Not found"}), 404


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/process", methods=["POST"])
def process():
    try:
        if "image" not in request.files:
            return jsonify({"error": "Missing image file"}), 400

        method = (request.form.get("method") or "").lower()
        ret_plots = (request.form.get("return_plots") or "false").lower() == "true"

        img_rgb = read_image(request.files["image"])
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

        plots = {}

        if method == "negative":
            result = negative_image(img_gray)
        elif method == "log":
            result = log_transformation(img_gray)
        elif method == "gamma":
            gamma = float(request.form.get("gamma", 1.0))
            result = gamma_correction(img_gray, gamma)
        elif method == "piecewise":
            mode = (request.form.get("pw_mode") or "manual").lower()
            if mode == "manual":
                r1, s1, r2, s2 = define_points_manual()
            elif mode == "minmax":
                r1, s1, r2, s2 = define_points_minmax(img_gray)
            elif mode == "percentile":
                r1, s1, r2, s2 = define_points_percentile(img_gray)
            elif mode in ("meanstd", "mean_std"):
                r1, s1, r2, s2 = define_points_mean_std(img_gray)
            else:
                return jsonify({"error": f"Unknown pw_mode: {mode}"}), 400

            result = piecewise_linear_numpy(img_gray, r1, s1, r2, s2)

            if ret_plots:
                plots["hist_in"] = plot_histogram_gray(img_gray, "Histogram - Input")
                plots["hist_out"] = plot_histogram_gray(result, "Histogram - Output")
                plots["pw_curve"] = plot_piecewise_curve(r1, s1, r2, s2)

            return jsonify(
                {
                    "result": image_to_base64(result),
                    "params": {"mode": mode, "r1": r1, "s1": s1, "r2": r2, "s2": s2},
                    "plots": plots if ret_plots else None,
                }
            )

        elif method == "hist_eq":
            result = histogram_equalization(img_gray)
        elif method == "clahe":
            clip_limit = float(request.form.get("clip_limit", 2.0))
            tiles = request.form.get("tile_grid_size", "8,8")
            try:
                ty, tx = [int(v) for v in tiles.split(",")]
            except Exception:
                ty, tx = 8, 8
            result = adaptive_histogram_equalization(img_gray, clip_limit, (ty, tx))

        elif method == "lp_prep":
            gamma = float(request.form.get("gamma", 0.5))
            clip = float(request.form.get("clip_limit", 2.0))
            tiles = request.form.get("tile_grid_size", "8,8")
            try:
                ty, tx = [int(v) for v in tiles.split(",")]
            except Exception:
                ty, tx = 8, 8
            thr = int(request.form.get("threshold", 128))
            result = pipeline_lp(
                img_gray, gamma=gamma, clip=clip, tiles=(ty, tx), thresh=thr
            )
        elif method == "gis_enhance":
            result = pipeline_gis(img_rgb)
        elif method == "medical_enhance":
            result = pipeline_medical(img_gray)
        elif method == "brighten_enhance":
            result = pipeline_brighten(img_gray)
        else:
            return jsonify({"error": "Unknown method"}), 400

        if ret_plots:
            in_gray = img_gray
            out_gray = (
                cv2.cvtColor(result, cv2.COLOR_RGB2GRAY) if result.ndim == 3 else result
            )
            plots["hist_in"] = plot_histogram_gray(in_gray, "Histogram - Input")
            plots["hist_out"] = plot_histogram_gray(out_gray, "Histogram - Output")

        return jsonify(
            {"result": image_to_base64(result), "plots": plots if ret_plots else None}
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))
    app.run(host=host, port=port, debug=True)

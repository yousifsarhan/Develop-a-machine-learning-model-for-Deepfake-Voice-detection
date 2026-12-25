"""Flask backend: python app.py  ->  http://localhost:5000"""
import atexit
import io
import math
import os
import secrets
import shutil
import subprocess
import tempfile
import time
import threading
from functools import wraps
from datetime import datetime

import imageio_ffmpeg
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample_poly
from flask import Flask, jsonify, render_template, request, send_file

import audio_utils as A
import config as C


# Bound decoded audio independently of the compressed upload size.
MAX_MEDIA_SECONDS = 300
MEDIA_DEMUXERS = (
    "aac,aiff,amr,ape,asf,avi,caf,flac,flv,matroska,webm,mov,mp3,"
    "mpeg,mpegts,ogg,rm,tta,w64,wav,wv"
)


def extract_audio(source, destination):
    """Decode the first audio stream to a bounded, mono PCM WAV."""
    try:
        with sf.SoundFile(source) as audio:
            if audio.frames > MAX_MEDIA_SECONDS * audio.samplerate:
                raise ValueError("The audio track is longer than 5 minutes.")
            mono = np.empty(audio.frames, dtype=np.float32)
            offset = 0
            for block in audio.blocks(blocksize=8192, dtype="float32", always_2d=True):
                mono[offset:offset + len(block)] = block.mean(axis=1)
                offset += len(block)
            mono = mono[:offset]
            if len(mono) and audio.samplerate != C.SAMPLE_RATE:
                divisor = math.gcd(audio.samplerate, C.SAMPLE_RATE)
                mono = resample_poly(mono, C.SAMPLE_RATE // divisor, audio.samplerate // divisor)
        sf.write(destination, mono, C.SAMPLE_RATE, subtype="FLOAT")
        return
    except sf.LibsndfileError:
        pass
    executable = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [
            executable, "-nostdin", "-v", "error",
            "-protocol_whitelist", "file", "-format_whitelist", MEDIA_DEMUXERS,
            "-i", source, "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-ac", "1", "-ar", str(C.SAMPLE_RATE), "-c:a", "pcm_f32le",
            "-t", str(MAX_MEDIA_SECONDS + 1), destination,
        ],
        check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )


def read_decoded_audio(path, normalize=True):
    samples, _ = sf.read(path, dtype="float32")
    error = A.check_audio(samples)
    return (A.peak_normalize(samples) if normalize and not error else samples), error


def draw_spectrogram(ax, samples):
    """Render a bounded preview without allocating an STFT for the whole clip."""
    from scipy.fft import rfft
    sample_rate = C.SAMPLE_RATE
    frame_size = 1024
    samples = np.asarray(samples, dtype=np.float32)
    if len(samples) < frame_size:
        samples = np.pad(samples, (0, frame_size - len(samples)))
    # Limit visualization memory for five-minute recordings on small servers.
    count = min(1200, 1 + (len(samples) - frame_size) // 256)
    starts = np.linspace(0, len(samples) - frame_size, count, dtype=np.int64)
    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_size)[starts]
    frames *= np.hanning(frame_size).astype(np.float32)
    spectrum = np.abs(rfft(frames, axis=1, workers=1))
    db = 20 * np.log10(np.maximum(spectrum, 1e-5))
    db -= db.max()
    return ax.imshow(db.T, origin="lower", aspect="auto", cmap="gray_r",
                     extent=(0, len(samples) / sample_rate, 0, sample_rate / 2),
                     vmin=-80, vmax=0)


_plot_lock = threading.Lock()


def serialized_plot(function):
    """Matplotlib has shared state: serialize image requests in local Flask."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        with _plot_lock:
            try:
                return function(*args, **kwargs)
            finally:
                plt.close("all")
    return wrapped


def create_app(detector):
    if getattr(detector, "device", None) == "cpu" and hasattr(detector, "torch"):
        detector.torch.set_num_threads(1)
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = C.MAX_UPLOAD_MB * 1024 * 1024
    tmp_dir = tempfile.mkdtemp(prefix="voicedet_")          # temporary store D1
    atexit.register(shutil.rmtree, tmp_dir, ignore_errors=True)
    files = {}                                              # id -> info about one uploaded file

    def cleanup_old(max_age=3600):
        for fid in [k for k, v in files.items() if time.time() - v["time"] > max_age]:
            drop(fid)

    def drop(fid):
        info = files.pop(fid, None)
        if info and os.path.exists(info["path"]):
            os.remove(info["path"])

    def get_file(fid):
        info = files.get(fid)
        if info is None:
            return None
        if not os.path.isfile(info["path"]):
            files.pop(fid, None)
            return None
        return info

    @app.errorhandler(413)
    def too_big(_):
        return jsonify(error=f"The file is larger than {C.MAX_UPLOAD_MB} MB."), 413

    @app.route("/")
    def index():
        return render_template("index.html")

    # ---- UC01: upload and validate (FR01, FR08) ----
    @app.route("/api/upload", methods=["POST"])
    def upload():
        cleanup_old()
        f = request.files.get("file")
        if f is None or f.filename == "":
            return jsonify(error="No file was selected."), 400
        fid = secrets.token_hex(8)
        path = os.path.join(tmp_dir, fid + ".wav")
        try:
            # Temporary storage can be cleared while a hosted worker stays alive.
            # Recreate the private upload directory before accepting new media.
            os.makedirs(tmp_dir, mode=0o700, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=tmp_dir) as upload_dir:
                extension = os.path.splitext(f.filename)[1].lower()
                if not (extension[1:].isascii() and extension[1:].isalnum() and len(extension) <= 10):
                    extension = ""
                source = os.path.join(upload_dir, "upload" + extension)
                f.save(source)
                size = os.path.getsize(source)
                extract_audio(source, path)
            y, error = read_decoded_audio(path)
            if not error and len(y) > MAX_MEDIA_SECONDS * C.SAMPLE_RATE:
                error = "The audio track is longer than 5 minutes."
        except subprocess.TimeoutExpired:
            error = "Audio extraction timed out. Try a shorter recording."
        except ValueError as exc:
            error = str(exc)
        except FileNotFoundError:
            app.logger.exception("Audio processing could not find a required file")
            error = "The server could not access its audio decoder or temporary file. Please try again."
        except (subprocess.CalledProcessError, OSError) as exc:
            app.logger.warning("Media decoding failed: %s", type(exc).__name__)
            if isinstance(exc, subprocess.CalledProcessError):
                app.logger.warning("FFmpeg: %s", exc.stderr.decode(errors="replace")[:400])
            error = "No readable audio track was found. Try a recording with sound."
        if error:
            if os.path.exists(path):
                os.remove(path)
            return jsonify(error=error), 400
        files[fid] = {"path": path, "name": os.path.basename(f.filename), "time": time.time(),
                      "size": size, "duration": len(y) / C.SAMPLE_RATE, "result": None}
        return jsonify(id=fid, name=files[fid]["name"], duration=files[fid]["duration"], size=files[fid]["size"])

    # ---- UC02: classify (FR02, FR03) and data for UC04 ----
    @app.route("/api/analyze/<fid>", methods=["POST"])
    def analyze(fid):
        info = get_file(fid)
        if info is None:
            return jsonify(error="File not found. Please upload it again."), 404
        y, error = read_decoded_audio(info["path"], normalize=getattr(detector, "normalize_input", True))
        if error:
            return jsonify(error=error), 400
        try:
            result = detector.analyze(y)
        except Exception as e:
            return jsonify(error=f"The detection model failed: {e}"), 500
        result["peaks"] = A.waveform_peaks(A.peak_normalize(y))
        result["duration"] = info["duration"]
        info["result"] = result
        return jsonify(result)

    # ---- UC05: playback, original or filtered (FR06, FR09) ----
    @app.route("/api/audio/<fid>")
    def audio(fid):
        info = get_file(fid)
        if info is None:
            return jsonify(error="File not found."), 404
        y, _ = read_decoded_audio(info["path"])
        band = request.args.get("band", "off")
        if band in C.BANDS:
            low, high = C.BANDS[band]
            y = A.band_filter(y, C.SAMPLE_RATE, low, high)
        elif band == "custom":
            try:
                low, high = float(request.args["low"]), float(request.args["high"])
            except (KeyError, ValueError):
                return jsonify(error="Custom band needs low and high values."), 400
            if not 0 < low < high < C.SAMPLE_RATE / 2:
                return jsonify(error="Use 0 < low < high < 8000 Hz."), 400
            y = A.band_filter(y, C.SAMPLE_RATE, low, high)
        return send_file(io.BytesIO(A.wav_bytes(y, C.SAMPLE_RATE)), mimetype="audio/wav")

    # ---- UC04: spectrogram image (FR07) ----
    def spectrogram_png(fid, with_axes=True, figsize=(8, 3)):
        info = get_file(fid)
        y, _ = read_decoded_audio(info["path"])
        fig, ax = plt.subplots(figsize=figsize, dpi=110)
        img = draw_spectrogram(ax, y)
        ax.set_ylim(0, 8000)
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")
        fig.colorbar(img, ax=ax, format="%+d dB")
        buf = io.BytesIO()
        fig.tight_layout(); fig.savefig(buf, format="png"); plt.close(fig)
        return buf.getvalue()

    @app.route("/api/spectrogram/<fid>.png")
    @serialized_plot
    def spectrogram(fid):
        if get_file(fid) is None:
            return jsonify(error="File not found."), 404
        return send_file(io.BytesIO(spectrogram_png(fid)), mimetype="image/png")

    # ---- UC03: sound cue (FR10) ----
    @app.route("/api/cue/<label>.wav")
    def cue(label):
        if label not in A.CUE_NOTES:
            return jsonify(error="Unknown cue."), 404
        y, sr = A.make_cue(label)
        return send_file(io.BytesIO(A.wav_bytes(y, sr)), mimetype="audio/wav")

    # ---- UC06: export (FR11) ----
    @app.route("/api/export/<fid>")
    @serialized_plot
    def export(fid):
        info = get_file(fid)
        if info is None or info["result"] is None:
            return jsonify(error="Analyze the file first."), 400
        r = info["result"]
        fig = plt.figure(figsize=(8, 5.2), dpi=110)
        fig.text(0.05, 0.94, "Voice analysis summary", fontsize=15, weight="bold")
        lines = [f"File: {info['name']}", f"Duration: {info['duration']:.1f} s",
                 f"Result: likely {r['label']}" if r["label"] != "uncertain" else "Result: uncertain",
                 f"Score: {r['score']:.2f}  (0 = real, 1 = synthetic)",
                 f"Date: {datetime.now():%Y-%m-%d %H:%M}",
                 "This result is an indication, not a proof."]
        for i, t in enumerate(lines):
            fig.text(0.05, 0.86 - i * 0.055, t, fontsize=10)
        ax = fig.add_axes([0.1, 0.1, 0.82, 0.38])
        draw_spectrogram(ax, read_decoded_audio(info["path"])[0])
        ax.set_ylim(0, 8000)
        buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
        return send_file(buf, mimetype="image/png", as_attachment=True, download_name="analysis_summary.png")

    @app.route("/api/file/<fid>", methods=["DELETE"])
    def remove(fid):
        drop(fid)
        return jsonify(ok=True)

    return app


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    from inference import DETECTORS, load_detector

    ap.add_argument("--detector", default="aasist", choices=DETECTORS)
    args = ap.parse_args()
    create_app(load_detector(args.detector)).run(host="127.0.0.1", port=5000)

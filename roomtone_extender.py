"""
Roomtone Extender v3

Extiende silencios/roomtone de una grabacion usando sintesis granular con:
- Rechazo de transientes (RMS local vs mediana)
- Normalizacion de nivel al RMS del source limpio
- Matching espectral post-proceso (EQ FIR minimo-fase)
- Jitter en hop y tamano de grano para eliminar periodicidad
- Overlap-add con ventana Hann
- Limpieza opcional con DeepFilterNet (wet/dry mix)
- Autodeteccion de silencios en grabaciones completas con Silero VAD
"""

import os
import tempfile
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import soundfile as sf


# ------------------------------------------------------------------
# Presets por defecto
# ------------------------------------------------------------------

DEFAULTS = {
    "grain_ms": 350,
    "overlap": 0.5,
    "jitter_hop_ms": 300,
    "jitter_grain_pct": 0.20,
    "gain_jitter_db": 0.4,
    "transient_threshold_db": 6.0,
    "spectral_match": True,
    "denoise_enabled": False,
    "denoise_strength": 0.3,
    "hum_enabled": False,
    "hum_mode": "auto",  # "auto", "50", "60"
    "hum_harmonics": 6,
    "hum_q": 30,
    "target_minutes": "0",
    "target_seconds": "30",
}


# ------------------------------------------------------------------
# Denoise opcional con DeepFilterNet (lazy load)
# ------------------------------------------------------------------

_df_cache = {"loaded": False, "model": None, "state": None, "sr": None, "error": None}


def denoiser_available():
    """Verifica sin cargar el modelo si las dependencias estan instaladas."""
    try:
        import df  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception as e:
        _df_cache["error"] = str(e)
        return False


def _load_df():
    if _df_cache["loaded"]:
        return _df_cache["model"], _df_cache["state"], _df_cache["sr"]
    from df.enhance import init_df
    model, state, _ = init_df()
    _df_cache.update(loaded=True, model=model, state=state, sr=state.sr())
    return model, state, state.sr()


def denoise_source(audio, sr, strength=1.0, progress_cb=None):
    """
    Corre DeepFilterNet sobre el audio y devuelve una mezcla wet/dry.
    strength=0.0 => original sin cambios
    strength=1.0 => 100% denoised (casi silencio digital para roomtone!)
    Recomendado: 0.2 - 0.4
    """
    import torch
    from df.enhance import enhance
    model, state, df_sr = _load_df()

    is_stereo = audio.ndim > 1 and audio.shape[1] > 1
    channels = [audio[:, c] for c in range(audio.shape[1])] if is_stereo else [audio if audio.ndim == 1 else audio[:, 0]]

    if sr != df_sr:
        import torchaudio
        channels = [
            torchaudio.functional.resample(
                torch.from_numpy(c.astype(np.float32)).unsqueeze(0), sr, df_sr
            ).squeeze(0).numpy()
            for c in channels
        ]
        work_sr = df_sr
    else:
        work_sr = sr
        channels = [c.astype(np.float32) for c in channels]

    denoised_channels = []
    for i, ch in enumerate(channels):
        t = torch.from_numpy(ch).unsqueeze(0)
        d = enhance(model, state, t).squeeze(0).numpy()
        denoised_channels.append(d)
        if progress_cb:
            progress_cb(0.5 * (i + 1) / len(channels))

    # Resample de vuelta al sr original si hizo falta
    if work_sr != sr:
        import torchaudio
        denoised_channels = [
            torchaudio.functional.resample(
                torch.from_numpy(c), work_sr, sr
            ).numpy() for c in denoised_channels
        ]
        channels = [
            torchaudio.functional.resample(
                torch.from_numpy(c), work_sr, sr
            ).numpy() for c in channels
        ]

    n = min(min(len(a), len(b)) for a, b in zip(channels, denoised_channels))
    mixed = np.stack(
        [(1 - strength) * c[:n] + strength * d[:n] for c, d in zip(channels, denoised_channels)],
        axis=1,
    )
    if not is_stereo:
        return mixed[:, 0].astype(np.float32)
    return mixed.astype(np.float32)


# ------------------------------------------------------------------
# Autodeteccion de silencios con Silero VAD (lazy load)
# ------------------------------------------------------------------

def vad_available():
    try:
        import silero_vad  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def format_time(s):
    m = int(s // 60)
    sec = s - m * 60
    return f"{m:02d}:{sec:05.2f}"


def detect_silence_candidates(audio_path, top_n=10, min_duration_s=2.0,
                              min_speech_ms=200, pad_ms=100, progress_cb=None):
    """
    Analiza un archivo completo y devuelve las mejores zonas de silencio, rankeadas.
    Score combina duracion, estacionariedad, nivel apropiado y ausencia de transientes.
    """
    from silero_vad import load_silero_vad, read_audio, get_speech_timestamps

    if progress_cb:
        progress_cb(0.05, "Cargando Silero VAD...")
    model = load_silero_vad()

    if progress_cb:
        progress_cb(0.15, "Leyendo audio a 16 kHz...")
    wav16 = read_audio(audio_path, sampling_rate=16000)

    if progress_cb:
        progress_cb(0.30, "Detectando voz...")
    speech_ts = get_speech_timestamps(
        wav16, model, sampling_rate=16000,
        min_speech_duration_ms=min_speech_ms,
    )

    if progress_cb:
        progress_cb(0.75, "Invirtiendo y midiendo silencios...")

    total_len_16k = len(wav16)
    silence_ranges_16k = []
    prev_end = 0
    for ts in speech_ts:
        if ts["start"] > prev_end:
            silence_ranges_16k.append((prev_end, ts["start"]))
        prev_end = ts["end"]
    if prev_end < total_len_16k:
        silence_ranges_16k.append((prev_end, total_len_16k))

    info = sf.info(audio_path)
    sr = info.samplerate
    factor = sr / 16000
    pad = int(sr * pad_ms / 1000)

    candidates = []
    for s16, e16 in silence_ranges_16k:
        s = int(s16 * factor) + pad
        e = int(e16 * factor) - pad
        dur = (e - s) / sr
        if dur < min_duration_s:
            continue
        chunk, _ = sf.read(audio_path, start=s, frames=e - s, always_2d=False)
        if chunk.ndim > 1:
            chunk = chunk.mean(axis=1)

        chunk = chunk.astype(np.float64)
        rms_db = 20 * np.log10(np.sqrt(np.mean(chunk ** 2)) + 1e-12)
        block = int(sr * 0.1)
        n_blocks = len(chunk) // block
        if n_blocks > 4:
            per_block = 20 * np.log10(
                np.sqrt(np.mean(chunk[: n_blocks * block].reshape(n_blocks, block) ** 2, axis=1)) + 1e-12
            )
            rms_std = float(np.std(per_block))
            transients = float(np.mean(per_block > (np.median(per_block) + 8)))
        else:
            rms_std = 0.0
            transients = 0.0

        dur_score = min(dur / 5.0, 2.0)
        stab_score = max(0.0, 3.0 - rms_std / 2.0)
        if -80 <= rms_db <= -30:
            level_score = 2.0
        elif rms_db < -80:
            level_score = -3.0
        else:
            level_score = -2.0
        trans_score = -5.0 * transients

        score = dur_score + stab_score + level_score + trans_score
        candidates.append({
            "start_s": s / sr,
            "end_s": e / sr,
            "duration_s": dur,
            "rms_db": rms_db,
            "rms_std_db": rms_std,
            "transient_ratio": transients,
            "score": score,
        })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    if progress_cb:
        progress_cb(1.0, f"{len(candidates)} candidatos encontrados.")
    return candidates[:top_n], sr


def extract_region(source_path, out_path, start_s, end_s):
    """Extrae una region a un WAV nuevo (24-bit)."""
    info = sf.info(source_path)
    sr = info.samplerate
    start = int(start_s * sr)
    frames = int((end_s - start_s) * sr)
    audio, _ = sf.read(source_path, start=start, frames=frames)
    sf.write(out_path, audio, sr, subtype="PCM_24")
    return out_path


# ------------------------------------------------------------------
# Filtro anti-hum (50/60 Hz + armonicos)
# ------------------------------------------------------------------

def detect_hum_frequency(audio, sr, candidates=(50.0, 60.0), window_seconds=8.0):
    """
    Devuelve la frecuencia de red dominante (50 o 60 Hz) por energia sumada en
    fundamental + primeros armonicos. Robusta al ruido de fondo.
    """
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    n = min(len(audio), int(sr * window_seconds))
    x = audio[:n].astype(np.float64)
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    energies = {}
    for f in candidates:
        e = 0.0
        for h in (f, 2 * f, 3 * f, 4 * f):
            m = (freqs > h - 1.5) & (freqs < h + 1.5)
            e += float(spec[m].sum() ** 2)
        energies[f] = e
    best = max(energies, key=energies.get)
    return best, energies


def apply_hum_notch(audio, sr, fundamental_hz, n_harmonics=6, q=30.0):
    """
    Aplica notch IIR con fase cero en la fundamental y sus primeros armonicos.
    """
    from scipy.signal import iirnotch, filtfilt

    was_1d = audio.ndim == 1
    y = audio.astype(np.float64)
    if was_1d:
        y = y[:, None]

    for h in range(1, n_harmonics + 1):
        f = fundamental_hz * h
        if f >= sr / 2 - 100:
            break
        b, a = iirnotch(w0=f / (sr / 2), Q=q)
        for c in range(y.shape[1]):
            y[:, c] = filtfilt(b, a, y[:, c])

    if was_1d:
        return y[:, 0].astype(np.float32)
    return y.astype(np.float32)


# ------------------------------------------------------------------
# Procesamiento
# ------------------------------------------------------------------

def detect_transient_mask(audio, sr, frame_ms=20, threshold_db=6.0):
    """Marca frames con RMS > mediana + threshold como sucios (True = zona limpia)."""
    frame = max(1, int(sr * frame_ms / 1000))
    n_frames = len(audio) // frame
    if n_frames < 4:
        return np.ones(len(audio), dtype=bool)
    trimmed = audio[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(trimmed ** 2, axis=1) + 1e-12)
    rms_db = 20 * np.log10(rms + 1e-12)
    clean_frames = rms_db < (np.median(rms_db) + threshold_db)
    mask = np.repeat(clean_frames, frame)
    if len(mask) < len(audio):
        mask = np.concatenate([mask, np.ones(len(audio) - len(mask), dtype=bool)])
    return mask


def pick_grain(source, mask, grain_len, rng, max_tries=25):
    n = len(source) - grain_len
    if n <= 0:
        return 0
    best_start, best_score = 0, -1.0
    for _ in range(max_tries):
        start = int(rng.integers(0, n))
        score = mask[start:start + grain_len].mean()
        if score > best_score:
            best_score = score
            best_start = start
        if score > 0.98:
            return start
    return best_start


def _avg_magnitude_spectrum(x, sr, mask=None, n_fft=4096, hop=1024):
    if x.ndim > 1:
        x = x.mean(axis=1)
    win = np.hanning(n_fft)
    mags = []
    for i in range(0, len(x) - n_fft, hop):
        if mask is not None and mask[i:i + n_fft].mean() < 0.9:
            continue
        mags.append(np.abs(np.fft.rfft(x[i:i + n_fft] * win)))
    return np.mean(mags, axis=0) if mags else None


def spectral_match(output, source, sr, source_mask, n_fft=4096, hop=1024, smooth_bins=8):
    """Fuerza el espectro promedio del output a matchear el del source limpio."""
    src_avg = _avg_magnitude_spectrum(source, sr, mask=source_mask, n_fft=n_fft, hop=hop)
    if src_avg is None:
        return output

    if output.ndim == 1:
        chans = [output]
    else:
        chans = [output[:, c] for c in range(output.shape[1])]

    result_chans = []
    for x in chans:
        out_avg = _avg_magnitude_spectrum(x, sr, mask=None, n_fft=n_fft, hop=hop)
        if out_avg is None:
            result_chans.append(x)
            continue
        ratio = (src_avg + 1e-12) / (out_avg + 1e-12)
        k = np.ones(smooth_bins) / smooth_bins
        ratio = np.convolve(ratio, k, mode="same")
        ratio = np.clip(ratio, 0.25, 4.0)

        win = np.hanning(n_fft)
        norm = np.zeros(len(x) + n_fft)
        acc = np.zeros(len(x) + n_fft)
        for i in range(0, len(x) - n_fft, hop):
            frame = x[i:i + n_fft] * win
            F = np.fft.rfft(frame) * ratio
            frame_out = np.fft.irfft(F, n_fft) * win
            acc[i:i + n_fft] += frame_out
            norm[i:i + n_fft] += win ** 2
        norm[norm < 1e-6] = 1.0
        result_chans.append((acc / norm)[:len(x)])

    if output.ndim == 1:
        return result_chans[0].astype(np.float32)
    return np.stack(result_chans, axis=1).astype(np.float32)


def extend_roomtone(
    source, sr, target_seconds,
    grain_ms=350, overlap=0.5,
    jitter_hop_ms=300, jitter_grain_pct=0.20,
    gain_jitter_db=0.4, transient_threshold_db=6.0,
    do_spectral_match=True,
    seed=None, progress_cb=None,
):
    rng = np.random.default_rng(seed)
    target_len = int(round(target_seconds * sr))

    if source.ndim == 1:
        channels, source_ch = 1, source[:, None]
    else:
        channels = source.shape[1]
        source_ch = source

    mono = source_ch.mean(axis=1).astype(np.float64)
    mask = detect_transient_mask(mono, sr, threshold_db=transient_threshold_db)

    clean_samples = mono[mask]
    if len(clean_samples) < sr * 0.5:
        clean_samples = mono
    target_rms = float(np.sqrt(np.mean(clean_samples ** 2)) + 1e-12)

    grain_len_base = int(sr * grain_ms / 1000)
    if grain_len_base >= len(source):
        raise ValueError(
            f"El clip fuente ({len(source)/sr:.2f}s) es mas corto que el tamano de grano "
            f"({grain_ms} ms). Carga un fragmento mas largo o baja el grano."
        )

    max_grain = int(grain_len_base * (1 + jitter_grain_pct))
    output = np.zeros((target_len + max_grain, channels), dtype=np.float64)
    weight = np.zeros(target_len + max_grain, dtype=np.float64)

    hop_base = max(1, int(grain_len_base * (1 - overlap)))
    jitter_hop_samples = int(sr * jitter_hop_ms / 1000)
    grain_delta = int(grain_len_base * jitter_grain_pct)

    pos = 0
    grain_count = 0
    while pos < target_len:
        this_grain_len = grain_len_base + int(rng.integers(-grain_delta, grain_delta + 1))
        this_grain_len = max(int(grain_len_base * 0.5), min(this_grain_len, len(source) - 1))

        start = pick_grain(mono, mask, this_grain_len, rng)
        grain = source_ch[start:start + this_grain_len].astype(np.float64)

        win = np.hanning(this_grain_len)[:, None]
        grain = grain * win

        gain = 10 ** (rng.uniform(-gain_jitter_db, gain_jitter_db) / 20.0)
        grain *= gain
        if rng.random() < 0.5:
            grain = -grain

        end = pos + this_grain_len
        if end > len(output):
            end = len(output)
            grain = grain[: end - pos]
            win = win[: end - pos]

        output[pos:end] += grain
        weight[pos:end] += win[:, 0]

        grain_count += 1
        if progress_cb and grain_count % 20 == 0:
            progress_cb(min(1.0, pos / target_len))

        j = int(rng.integers(-jitter_hop_samples, jitter_hop_samples + 1)) if jitter_hop_samples > 0 else 0
        pos += max(1, hop_base + j)

    weight[weight < 1e-6] = 1.0
    output = output / weight[:, None]
    output = output[:target_len]

    # Nivel al RMS del source limpio
    out_rms = float(np.sqrt(np.mean(output.mean(axis=1) ** 2)) + 1e-12)
    output = output * (target_rms / out_rms)

    # Matching espectral
    if do_spectral_match:
        output = spectral_match(output, source_ch, sr, mask)
        out_rms = float(np.sqrt(np.mean(output.mean(axis=1) ** 2)) + 1e-12)
        output = output * (target_rms / out_rms)

    fade = min(int(sr * 0.03), target_len // 4)
    if fade > 0:
        ramp = np.linspace(0, 1, fade)[:, None]
        output[:fade] *= ramp
        output[-fade:] *= ramp[::-1]

    if progress_cb:
        progress_cb(1.0)

    if channels == 1:
        return output[:, 0].astype(np.float32)
    return output.astype(np.float32)


# ------------------------------------------------------------------
# GUI
# ------------------------------------------------------------------

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Roomtone Extender")
        self.geometry("720x960")
        self.resizable(False, False)

        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.target_minutes = tk.StringVar(value=DEFAULTS["target_minutes"])
        self.target_seconds = tk.StringVar(value=DEFAULTS["target_seconds"])
        self.grain_ms = tk.IntVar(value=DEFAULTS["grain_ms"])
        self.overlap = tk.DoubleVar(value=DEFAULTS["overlap"])
        self.jitter_hop = tk.IntVar(value=DEFAULTS["jitter_hop_ms"])
        self.jitter_grain = tk.DoubleVar(value=DEFAULTS["jitter_grain_pct"])
        self.transient_db = tk.DoubleVar(value=DEFAULTS["transient_threshold_db"])
        self.spectral_match = tk.BooleanVar(value=DEFAULTS["spectral_match"])
        self.denoise_enabled = tk.BooleanVar(value=DEFAULTS["denoise_enabled"])
        self.denoise_strength = tk.DoubleVar(value=DEFAULTS["denoise_strength"])
        self.hum_enabled = tk.BooleanVar(value=DEFAULTS["hum_enabled"])
        self.hum_mode = tk.StringVar(value=DEFAULTS["hum_mode"])
        self.hum_harmonics = tk.IntVar(value=DEFAULTS["hum_harmonics"])
        self.hum_q = tk.IntVar(value=DEFAULTS["hum_q"])
        self.hum_detected_label = tk.StringVar(value="")
        self.vad_scene_path = tk.StringVar()
        self.vad_status = tk.StringVar(value="")
        self.vad_candidates = []
        self.status = tk.StringVar(value="Listo.")
        self.progress = tk.DoubleVar(value=0.0)

        self._build_ui()

    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}

        # --- Detector de silencios ---
        frm_vad = ttk.LabelFrame(self, text="Autodetectar silencios en una grabacion completa (opcional)")
        frm_vad.pack(fill="x", **pad)

        vad_ok = vad_available()

        ttk.Label(frm_vad, text="Grabacion (escena entera):").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(frm_vad, textvariable=self.vad_scene_path, width=54).grid(row=0, column=1, padx=4)
        ttk.Button(frm_vad, text="Elegir...", command=self.pick_scene).grid(row=0, column=2, padx=4)

        self.btn_analyze = ttk.Button(frm_vad, text="Analizar", command=self.run_vad)
        self.btn_analyze.grid(row=1, column=0, padx=6, pady=4, sticky="w")
        ttk.Label(frm_vad, textvariable=self.vad_status, foreground="#555")\
            .grid(row=1, column=1, columnspan=2, sticky="w", padx=6)

        cols = ("rank", "inicio", "fin", "duracion", "rms", "estab", "trans", "score")
        headings = ("#", "Inicio", "Fin", "Dur (s)", "RMS dB", "Estab", "Trans", "Score")
        widths = (30, 70, 70, 55, 60, 50, 50, 55)
        self.tree = ttk.Treeview(frm_vad, columns=cols, show="headings", height=6)
        for c, h, w in zip(cols, headings, widths):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="center")
        self.tree.grid(row=2, column=0, columnspan=3, sticky="ew", padx=6, pady=4)

        ttk.Button(frm_vad, text="Usar seleccionado como fuente", command=self.use_candidate)\
            .grid(row=3, column=0, columnspan=2, sticky="w", padx=6, pady=4)

        if not vad_ok:
            self.btn_analyze.state(["disabled"])
            ttk.Label(
                frm_vad, foreground="#a35",
                text="Silero VAD no instalado. Ejecuta: pip install silero-vad torch torchaudio",
            ).grid(row=4, column=0, columnspan=3, sticky="w", padx=6, pady=2)

        frm_io = ttk.LabelFrame(self, text="Archivos")
        frm_io.pack(fill="x", **pad)
        ttk.Label(frm_io, text="Silencio de origen (WAV/FLAC):").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(frm_io, textvariable=self.input_path, width=54).grid(row=0, column=1, padx=4)
        ttk.Button(frm_io, text="Elegir...", command=self.pick_input).grid(row=0, column=2, padx=4)
        ttk.Label(frm_io, text="Guardar como:").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(frm_io, textvariable=self.output_path, width=54).grid(row=1, column=1, padx=4)
        ttk.Button(frm_io, text="Elegir...", command=self.pick_output).grid(row=1, column=2, padx=4)

        frm_dur = ttk.LabelFrame(self, text="Duracion de salida")
        frm_dur.pack(fill="x", **pad)
        ttk.Label(frm_dur, text="Minutos:").grid(row=0, column=0, padx=6, pady=6)
        ttk.Entry(frm_dur, textvariable=self.target_minutes, width=6).grid(row=0, column=1)
        ttk.Label(frm_dur, text="Segundos:").grid(row=0, column=2, padx=6)
        ttk.Entry(frm_dur, textvariable=self.target_seconds, width=6).grid(row=0, column=3)

        frm_adv = ttk.LabelFrame(self, text="Parametros")
        frm_adv.pack(fill="x", **pad)

        def slider_row(row, label, var, lo, hi, fmt="{:.2f}"):
            ttk.Label(frm_adv, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=4)
            ttk.Scale(frm_adv, from_=lo, to=hi, variable=var, orient="horizontal", length=320).grid(row=row, column=1)
            lbl = ttk.Label(frm_adv, text=fmt.format(var.get()))
            lbl.grid(row=row, column=2, padx=6)
            def upd(*_): lbl.config(text=fmt.format(var.get()))
            var.trace_add("write", upd)

        slider_row(0, "Tamano de grano (ms):", self.grain_ms, 100, 800, "{:.0f}")
        slider_row(1, "Overlap:", self.overlap, 0.3, 0.8, "{:.2f}")
        slider_row(2, "Jitter hop (ms):", self.jitter_hop, 0, 500, "{:.0f}")
        slider_row(3, "Jitter tamano grano:", self.jitter_grain, 0.0, 0.4, "{:.2f}")
        slider_row(4, "Rechazo transientes (dB):", self.transient_db, 2.0, 15.0, "{:.1f}")

        ttk.Checkbutton(frm_adv, text="Matching espectral (fuerza espectro identico al source limpio)",
                        variable=self.spectral_match).grid(row=5, column=0, columnspan=3, sticky="w", padx=6, pady=4)

        # --- Denoiser con IA ---
        frm_ai = ttk.LabelFrame(self, text="Limpieza con IA (opcional)")
        frm_ai.pack(fill="x", **pad)

        df_ok = denoiser_available()

        self.chk_denoise = ttk.Checkbutton(
            frm_ai,
            text="Limpiar el silencio con IA (DeepFilterNet) antes de extender",
            variable=self.denoise_enabled,
        )
        self.chk_denoise.grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=4)

        ttk.Label(frm_ai, text="Intensidad de limpieza:").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        ttk.Scale(frm_ai, from_=0.0, to=1.0, variable=self.denoise_strength, orient="horizontal", length=320)\
            .grid(row=1, column=1)
        self.lbl_strength = ttk.Label(frm_ai, text=f"{self.denoise_strength.get():.2f}")
        self.lbl_strength.grid(row=1, column=2, padx=6)
        self.denoise_strength.trace_add("write", lambda *_: self.lbl_strength.config(text=f"{self.denoise_strength.get():.2f}"))

        warn = ttk.Label(
            frm_ai,
            foreground="#a35",
            text="Nota: al 100% borra completamente el roomtone. Usar 0.20-0.40 para limpiar clicks/voces sin matar textura.",
            wraplength=520,
        )
        warn.grid(row=2, column=0, columnspan=3, sticky="w", padx=6, pady=2)

        if not df_ok:
            self.chk_denoise.state(["disabled"])
            self.denoise_enabled.set(False)
            ttk.Label(
                frm_ai, foreground="#a35",
                text="DeepFilterNet no instalado. Ejecuta: pip install deepfilternet torch torchaudio",
            ).grid(row=3, column=0, columnspan=3, sticky="w", padx=6, pady=2)

        # --- Filtro anti-hum ---
        frm_hum = ttk.LabelFrame(self, text="Filtro anti-hum (50/60 Hz)")
        frm_hum.pack(fill="x", **pad)

        ttk.Checkbutton(
            frm_hum,
            text="Filtrar zumbido electrico (fundamental + armonicos)",
            variable=self.hum_enabled,
        ).grid(row=0, column=0, columnspan=4, sticky="w", padx=6, pady=4)

        ttk.Label(frm_hum, text="Frecuencia de red:").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        radios = ttk.Frame(frm_hum)
        radios.grid(row=1, column=1, columnspan=3, sticky="w")
        ttk.Radiobutton(radios, text="Auto (detectar)", variable=self.hum_mode, value="auto").pack(side="left", padx=4)
        ttk.Radiobutton(radios, text="50 Hz", variable=self.hum_mode, value="50").pack(side="left", padx=4)
        ttk.Radiobutton(radios, text="60 Hz", variable=self.hum_mode, value="60").pack(side="left", padx=4)
        ttk.Label(frm_hum, textvariable=self.hum_detected_label, foreground="#367").grid(row=1, column=3, sticky="w", padx=6)

        ttk.Label(frm_hum, text="Cantidad de armonicos:").grid(row=2, column=0, sticky="w", padx=6, pady=4)
        ttk.Scale(frm_hum, from_=2, to=10, variable=self.hum_harmonics, orient="horizontal", length=280)\
            .grid(row=2, column=1, columnspan=2, sticky="ew")
        lbl_h = ttk.Label(frm_hum, text=f"{self.hum_harmonics.get()}")
        lbl_h.grid(row=2, column=3, padx=6)
        self.hum_harmonics.trace_add("write", lambda *_: lbl_h.config(text=f"{self.hum_harmonics.get()}"))

        ttk.Label(frm_hum, text="Ancho del filtro (Q):").grid(row=3, column=0, sticky="w", padx=6, pady=4)
        ttk.Scale(frm_hum, from_=10, to=50, variable=self.hum_q, orient="horizontal", length=280)\
            .grid(row=3, column=1, columnspan=2, sticky="ew")
        lbl_q = ttk.Label(frm_hum, text=f"{self.hum_q.get()}")
        lbl_q.grid(row=3, column=3, padx=6)
        self.hum_q.trace_add("write", lambda *_: lbl_q.config(text=f"{self.hum_q.get()}"))

        ttk.Label(
            frm_hum, foreground="#555", wraplength=560,
            text="Q alto (>30) = notch angosto, mata solo el tono. Q bajo (<20) = mas ancho, tambien atenua frecuencias cercanas. Auto elige entre 50 y 60 Hz segun la energia dominante del source.",
        ).grid(row=4, column=0, columnspan=4, sticky="w", padx=6, pady=2)

        ttk.Button(self, text="Restaurar valores por defecto", command=self.reset_defaults)\
            .pack(anchor="w", padx=16, pady=(0, 4))

        frm_go = ttk.Frame(self)
        frm_go.pack(fill="x", **pad)
        self.btn = ttk.Button(frm_go, text="Generar roomtone", command=self.run)
        self.btn.pack(side="left")
        ttk.Progressbar(frm_go, variable=self.progress, maximum=1.0, length=400).pack(side="left", padx=10)

        ttk.Label(self, textvariable=self.status, foreground="#555").pack(fill="x", padx=12, pady=6)

    def reset_defaults(self):
        self.grain_ms.set(DEFAULTS["grain_ms"])
        self.overlap.set(DEFAULTS["overlap"])
        self.jitter_hop.set(DEFAULTS["jitter_hop_ms"])
        self.jitter_grain.set(DEFAULTS["jitter_grain_pct"])
        self.transient_db.set(DEFAULTS["transient_threshold_db"])
        self.spectral_match.set(DEFAULTS["spectral_match"])
        self.denoise_enabled.set(DEFAULTS["denoise_enabled"])
        self.denoise_strength.set(DEFAULTS["denoise_strength"])
        self.hum_enabled.set(DEFAULTS["hum_enabled"])
        self.hum_mode.set(DEFAULTS["hum_mode"])
        self.hum_harmonics.set(DEFAULTS["hum_harmonics"])
        self.hum_q.set(DEFAULTS["hum_q"])
        self.hum_detected_label.set("")
        self.target_minutes.set(DEFAULTS["target_minutes"])
        self.target_seconds.set(DEFAULTS["target_seconds"])
        self.status.set("Valores restaurados a los preajustes.")

    def pick_scene(self):
        path = filedialog.askopenfilename(
            title="Elegi la grabacion completa",
            filetypes=[("Audio", "*.wav *.flac *.aiff *.aif"), ("Todos", "*.*")],
        )
        if path:
            self.vad_scene_path.set(path)
            self.vad_status.set("Listo para analizar.")
            for i in self.tree.get_children():
                self.tree.delete(i)

    def run_vad(self):
        path = self.vad_scene_path.get()
        if not path or not os.path.isfile(path):
            messagebox.showerror("Error", "Elegi un archivo de escena valido.")
            return
        self.btn_analyze.state(["disabled"])
        self.vad_status.set("Analizando...")
        for i in self.tree.get_children():
            self.tree.delete(i)
        threading.Thread(target=self._vad_worker, args=(path,), daemon=True).start()

    def _vad_worker(self, path):
        try:
            def cb(p, msg=""):
                self.progress.set(p)
                if msg:
                    self.vad_status.set(msg)
            cands, sr = detect_silence_candidates(path, top_n=15, progress_cb=cb)
            self.vad_candidates = cands
            for i, c in enumerate(cands):
                self.tree.insert("", "end", iid=str(i), values=(
                    i + 1,
                    format_time(c["start_s"]),
                    format_time(c["end_s"]),
                    f"{c['duration_s']:.1f}",
                    f"{c['rms_db']:.1f}",
                    f"{c['rms_std_db']:.2f}",
                    f"{c['transient_ratio']:.2f}",
                    f"{c['score']:.2f}",
                ))
            if cands:
                self.tree.selection_set("0")
                self.vad_status.set(f"{len(cands)} candidatos. Seleccioname uno y 'Usar seleccionado'.")
            else:
                self.vad_status.set("No se encontraron silencios utilizables.")
        except Exception as e:
            self.vad_status.set(f"Error: {e}")
            messagebox.showerror("Error VAD", str(e))
        finally:
            self.btn_analyze.state(["!disabled"])
            self.progress.set(0.0)

    def use_candidate(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Info", "Elegi un candidato de la lista primero.")
            return
        idx = int(sel[0])
        c = self.vad_candidates[idx]
        scene_path = self.vad_scene_path.get()
        base = os.path.splitext(os.path.basename(scene_path))[0]
        out_dir = tempfile.gettempdir()
        clip_path = os.path.join(
            out_dir, f"{base}_silencio_{int(c['start_s'])}-{int(c['end_s'])}s.wav"
        )
        try:
            extract_region(scene_path, clip_path, c["start_s"], c["end_s"])
        except Exception as e:
            messagebox.showerror("Error", f"No pude extraer la region: {e}")
            return
        self.input_path.set(clip_path)
        b, _ = os.path.splitext(scene_path)
        self.output_path.set(b + f"_roomtone_extendido.wav")
        self.status.set(f"Fuente lista: {clip_path}")

    def pick_input(self):
        path = filedialog.askopenfilename(
            title="Elegi el clip de silencio",
            filetypes=[("Audio", "*.wav *.flac *.aiff *.aif"), ("Todos", "*.*")],
        )
        if path:
            self.input_path.set(path)
            base, _ = os.path.splitext(path)
            self.output_path.set(base + "_roomtone_extendido.wav")

    def pick_output(self):
        path = filedialog.asksaveasfilename(
            title="Guardar roomtone extendido",
            defaultextension=".wav",
            filetypes=[("WAV", "*.wav")],
        )
        if path:
            self.output_path.set(path)

    def run(self):
        if not self.input_path.get() or not os.path.isfile(self.input_path.get()):
            messagebox.showerror("Error", "Elegi un archivo de origen valido.")
            return
        if not self.output_path.get():
            messagebox.showerror("Error", "Elegi donde guardar la salida.")
            return
        try:
            total = float(self.target_minutes.get() or 0) * 60 + float(self.target_seconds.get() or 0)
            if total <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Error", "Duracion invalida.")
            return

        self.btn.config(state="disabled")
        self.status.set("Procesando...")
        self.progress.set(0.0)
        threading.Thread(target=self._worker, args=(total,), daemon=True).start()

    def _worker(self, total_seconds):
        try:
            audio, sr = sf.read(self.input_path.get(), always_2d=False)
            if audio.dtype not in (np.float32, np.float64):
                audio = audio.astype(np.float32)

            # 1. Limpieza opcional con IA
            if self.denoise_enabled.get() and denoiser_available():
                self.status.set("Cargando DeepFilterNet...")
                strength = float(self.denoise_strength.get())
                def cb_dn(p):
                    self.progress.set(p * 0.3)
                    self.status.set(f"Limpiando con IA... {int(p*100)}%")
                audio = denoise_source(audio, sr, strength=strength, progress_cb=cb_dn)
                progress_offset = 0.3
            else:
                progress_offset = 0.0

            # 2. Filtro anti-hum
            if self.hum_enabled.get():
                mode = self.hum_mode.get()
                if mode == "auto":
                    f_det, energies = detect_hum_frequency(audio, sr)
                    self.hum_detected_label.set(
                        f"detectado {int(f_det)} Hz (energia 50={energies[50.0]:.1e}, 60={energies[60.0]:.1e})"
                    )
                else:
                    f_det = float(mode)
                    self.hum_detected_label.set(f"forzado {int(f_det)} Hz")
                self.status.set(f"Filtro anti-hum {int(f_det)} Hz + armonicos...")
                audio = apply_hum_notch(
                    audio, sr,
                    fundamental_hz=f_det,
                    n_harmonics=int(self.hum_harmonics.get()),
                    q=float(self.hum_q.get()),
                )

            # 3. Sintesis granular
            def cb(p):
                real_p = progress_offset + (1 - progress_offset) * p
                self.progress.set(real_p)
                self.status.set(f"Procesando... {int(real_p*100)}%")

            out = extend_roomtone(
                audio, sr,
                target_seconds=total_seconds,
                grain_ms=int(self.grain_ms.get()),
                overlap=float(self.overlap.get()),
                jitter_hop_ms=int(self.jitter_hop.get()),
                jitter_grain_pct=float(self.jitter_grain.get()),
                transient_threshold_db=float(self.transient_db.get()),
                do_spectral_match=bool(self.spectral_match.get()),
                progress_cb=cb,
            )
            sf.write(self.output_path.get(), out, sr, subtype="PCM_24")
            self.status.set(f"Listo: {self.output_path.get()}")
            messagebox.showinfo("Terminado", "Roomtone generado correctamente.")
        except Exception as e:
            self.status.set(f"Error: {e}")
            messagebox.showerror("Error", str(e))
        finally:
            self.btn.config(state="normal")
            self.progress.set(0.0)


if __name__ == "__main__":
    App().mainloop()

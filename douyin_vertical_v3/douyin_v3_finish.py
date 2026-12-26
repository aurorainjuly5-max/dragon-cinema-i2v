"""Finish v3 fast 9:16 video: streaming 16x pure t=0.5 RIFE speed ramp -> 60fps + 180-deg shutter + 3-layer audio."""

import gc
import inspect
import shutil
import subprocess
import sys
import urllib.request
import wave
import zipfile
from collections import OrderedDict
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AudioLDMPipeline
from scipy.io import wavfile

WORK_DIR = Path("/content/douyin_v3")
RIFE_DIR = WORK_DIR / "Practical-RIFE"


def _load_rife_model():
    train_log = RIFE_DIR / "train_log"
    if not RIFE_DIR.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/hzwer/Practical-RIFE.git",
                str(RIFE_DIR),
            ],
            check=True,
        )
    train_log.mkdir(parents=True, exist_ok=True)
    if not (train_log / "flownet.pkl").exists():
        zip_path = WORK_DIR / "RIFE_v4.26.zip"
        urllib.request.urlretrieve(
            "https://huggingface.co/Bash2X/RIFE-Models/resolve/main/RIFE_v4.26.zip",
            str(zip_path),
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(str(WORK_DIR / "rife_ext"))
        for f in (WORK_DIR / "rife_ext").rglob("*"):
            if f.is_file() and f.suffix in (".pkl", ".py"):
                shutil.copy2(f, train_log / f.name)

    if str(RIFE_DIR) not in sys.path:
        sys.path.insert(0, str(RIFE_DIR))
    from train_log.RIFE_HDv3 import Model

    model = Model()
    model.load_model(str(train_log), -1)
    model.eval()
    model.device()
    return model


def _build_speed_ramp_positions(
    n_src: int, target_sec: float, fps: float = 60.0
) -> np.ndarray:
    """Smooth C2 monotonic speed-ramp curve: punchy roar hook -> fast rush -> heroic soar."""
    n_out = round(target_sec * fps) + 1
    u = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    # Brisk speed envelope: 0.88x at 0s roar -> 1.16x mid-flight sprint -> 1.04x castle climb
    ramp_up = 0.5 * (1.0 - np.cos(np.pi * np.clip(u / 0.22, 0.0, 1.0)))
    ease_end = 0.5 * (1.0 - np.cos(np.pi * np.clip((u - 0.78) / 0.22, 0.0, 1.0)))
    speed = 0.88 + 0.28 * ramp_up - 0.12 * ease_end
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (speed[:-1] + speed[1:]))])
    return cum / cum[-1] * float(n_src - 1)


def _subdivide_pair_16x_pure_midpoint(
    model, supports_ts: bool, arr_a: np.ndarray, arr_b: np.ndarray
) -> list[np.ndarray]:
    """Expand ONE raw pair (a, b) into 17 frames (0/16..16/16) strictly using timestep=0.5."""
    device = torch.device("cuda")
    h, w = arr_a.shape[:2]
    pad_h = ((h - 1) // 64 + 1) * 64 - h
    pad_w = ((w - 1) // 64 + 1) * 64 - w

    def to_t(arr: np.ndarray) -> torch.Tensor:
        t = (
            torch.from_numpy(arr)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device, non_blocking=True)
            .float()
            / 255.0
        )
        if pad_h or pad_w:
            t = F.pad(t, (0, pad_w, 0, pad_h), mode="replicate")
        return t

    def to_np(t: torch.Tensor) -> np.ndarray:
        return (
            (t[0, :, :h, :w].clamp(0.0, 1.0) * 255.0)
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )

    with torch.no_grad():
        seq = [to_t(arr_a), to_t(arr_b)]
        for _ in range(4):  # 2 -> 3 -> 5 -> 9 -> 17 (strictly t=0.5!)
            nxt = [seq[0]]
            for i in range(len(seq) - 1):
                mid = (
                    model.inference(seq[i], seq[i + 1], timestep=0.5)
                    if supports_ts
                    else model.inference(seq[i], seq[i + 1])
                )
                nxt.append(mid)
                nxt.append(seq[i + 1])
            seq = nxt
        out = [to_np(t) for t in seq]
    return out


def render_speed_ramped_60fps(
    raw_frames: np.ndarray, out_silent_mp4: Path, target_sec: float | None = None
) -> tuple[int, float]:
    """Stream 16x pure t=0.5 RIFE + speed ramp + 180-deg shutter -> exact 60.0fps CFR."""
    n_src = len(raw_frames)
    if target_sec is None:
        # 81f -> 4.65s (~17.2fps avg, peaking ~19.6fps); 69f -> 4.15s (~16.4fps avg)
        target_sec = round(min(4.80, max(3.80, (n_src - 1) / 17.2)), 2)

    positions = _build_speed_ramp_positions(n_src, target_sec, fps=60.0)
    n_out = len(positions)
    print(
        f"[RIFE-16X] {n_src} raw frames -> {n_out}f @ 60.0fps ({n_out / 60.0:.2f}s, "
        f"eff avg {(n_src - 1) / target_sec:.2f}fps)"
    )

    rife_model = _load_rife_model()
    supports_ts = "timestep" in inspect.signature(rife_model.inference).parameters
    cache: OrderedDict[int, list[np.ndarray]] = OrderedDict()

    def get_interval(idx: int) -> list[np.ndarray]:
        if idx in cache:
            cache.move_to_end(idx)
            return cache[idx]
        sub = _subdivide_pair_16x_pure_midpoint(
            rife_model, supports_ts, raw_frames[idx], raw_frames[idx + 1]
        )
        cache[idx] = sub
        while len(cache) > 4:
            cache.popitem(last=False)
        return sub

    def sample_at(s: float) -> np.ndarray:
        s_clamped = max(0.0, min(float(n_src - 1), s))
        idx = min(int(s_clamped), n_src - 2)
        u16 = (s_clamped - idx) * 16.0
        j = min(int(u16), 15)
        alpha = u16 - j
        sub = get_interval(idx)
        if alpha < 1e-4:
            return sub[j].astype(np.float32)
        return (1.0 - alpha) * sub[j].astype(np.float32) + alpha * sub[j + 1].astype(
            np.float32
        )

    writer = imageio.get_writer(
        str(out_silent_mp4),
        fps=60.0,
        codec="libx264",
        quality=None,
        output_params=[
            "-profile:v",
            "high",
            "-level:v",
            "4.0",
            "-preset",
            "slow",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "60",
        ],
        macro_block_size=16,
    )

    prev_small = None
    diffs = []
    for k in range(n_out):
        s_k = float(positions[k])
        local_step = (
            float(positions[min(n_out - 1, k + 1)] - positions[max(0, k - 1)]) * 0.5
        )
        ds = 0.45 * local_step
        f_prev = sample_at(s_k - ds)
        f_cur = sample_at(s_k)
        f_next = sample_at(s_k + ds)
        blended = np.clip(
            0.18 * f_prev + 0.64 * f_cur + 0.18 * f_next, 0.0, 255.0
        ).astype(np.uint8)
        writer.append_data(blended)

        small = blended[::8, ::8, :].astype(np.float32)
        if prev_small is not None:
            diffs.append(float(np.mean(np.abs(small - prev_small))))
        prev_small = small

    writer.close()
    cache.clear()
    rife_model.flownet.cpu()
    torch.cuda.empty_cache()
    gc.collect()

    arr = np.array(diffs)
    m4 = [round(float(arr[r::4].mean()), 3) for r in range(4)]
    m5 = [round(float(arr[r::5].mean()), 3) for r in range(5)]
    dur = n_out / 60.0
    print(
        f"[RIFE DONE] {out_silent_mp4.name}: {n_out}f @ 60.0fps ({dur:.2f}s) | "
        f"mod4={m4} (unif={min(m4) / (max(m4) + 1e-6):.3f}) | "
        f"mod5={m5} (unif={min(m5) / (max(m5) + 1e-6):.3f}) | min_MAE={arr.min():.3f}"
    )
    return n_out, dur


def _fft_bandpass(sig: np.ndarray, sr: int, f_lo: float, f_hi: float) -> np.ndarray:
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(len(sig), 1.0 / sr)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    return np.fft.irfft(spec * mask, n=len(sig)).astype(np.float32)


def _synth_fast_accents(out_wav: Path, duration: float, sr: int = 48000):
    n = round(duration * sr)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(3030)
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    events = [
        (0.14, 0.28, 62.0, 26.0, 1.00, True),  # Immediate 0.14s Douyin hook slam!
        (duration * 0.42, 0.46, 52.0, 25.0, 0.90, False),  # High-speed dive whoosh
        (duration * 0.78, 0.56, 46.0, 28.0, 0.75, True),  # Castle soar climax
    ]
    for peak_t, width, f_hi, f_lo, gain, pan_lr in events:
        env = np.exp(-(((t - peak_t) / width) ** 2))
        n_lo = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sr, 80.0, 440.0)
        n_hi = _fft_bandpass(
            rng.standard_normal(n).astype(np.float32), sr, 400.0, 1800.0
        )
        rise = np.clip((t - (peak_t - width * 1.2)) / (width * 2.0), 0.0, 1.0)
        whoosh = (n_lo * 1.25 + n_hi * (0.25 + 0.58 * rise)) * env * gain

        sub_t = t - (peak_t + 0.03)
        sub_env = np.exp(-np.clip(sub_t, 0.0, 8.0) / 0.36) * (sub_t >= 0.0)
        inst_f = f_lo + (f_hi - f_lo) * np.exp(-np.clip(sub_t, 0.0, 8.0) / 0.20)
        sub_drop = np.sin(2.0 * np.pi * np.cumsum(inst_f) / sr) * sub_env * 0.68 * gain

        pan = np.clip((t - (peak_t - width)) / (2.0 * width), 0.15, 0.85)
        if not pan_lr:
            pan = 1.0 - pan
        left += whoosh * (1.12 - 0.48 * pan) + sub_drop
        right += whoosh * (0.64 + 0.48 * pan) + sub_drop

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    pcm = (stereo / peak * 0.90 * 32767.0).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def generate_audio_and_mux(silent_mp4: Path, duration: float) -> Path:
    sfx_wav = WORK_DIR / "sfx_dragon_fast.wav"
    music_wav = WORK_DIR / "sfx_music_fast.wav"
    accents_wav = WORK_DIR / "sfx_accents_fast.wav"
    final_mp4 = WORK_DIR / "dragon_douyin_9x16_fast_castle_60fps.mp4"

    _synth_fast_accents(accents_wav, duration + 0.4)

    print(f"[AUDIO] Loading AudioLDM ({duration + 0.4:.2f}s)...")
    pipe = AudioLDMPipeline.from_pretrained(
        "cvssp/audioldm-s-full-v2", torch_dtype=torch.float16
    ).to("cuda")

    sfx = pipe(
        "Immediate fierce colossal dragon roar, rapid thunderous heavy leather wing beats slashing through rushing high-speed alpine wind, intense blockbuster movie foley",
        negative_prompt="low quality, speech, talking, vocals, static glitch, silence",
        audio_length_in_s=duration + 0.4,
        num_inference_steps=80,
        generator=torch.Generator("cuda").manual_seed(931),
    ).audios[0]
    wavfile.write(str(sfx_wav), rate=16000, data=np.clip(sfx, -1.0, 1.0))

    music = pipe(
        "Fast-paced intense epic fantasy movie trailer music, immediate deep war drum slam and heroic brass horns building rapidly into a thrilling triumphant climax",
        negative_prompt="low quality, pop beat, vocals, singing, speech, slow ambient",
        audio_length_in_s=duration + 0.4,
        num_inference_steps=80,
        generator=torch.Generator("cuda").manual_seed(932),
    ).audios[0]
    wavfile.write(str(music_wav), rate=16000, data=np.clip(music, -1.0, 1.0))

    del pipe
    torch.cuda.empty_cache()
    gc.collect()

    fade_out_st = max(0.0, duration - 0.45)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(silent_mp4),
            "-i",
            str(sfx_wav),
            "-i",
            str(music_wav),
            "-i",
            str(accents_wav),
            "-filter_complex",
            (
                f"[1:a]aresample=48000,volume=1.20[a1];"
                f"[2:a]aresample=48000,volume=0.58[a2];"
                f"[3:a]aresample=48000,volume=0.72[a3];"
                f"[a1][a2][a3]amix=inputs=3:duration=first:dropout_transition=1,"
                f"afade=t=in:st=0:d=0.08,afade=t=out:st={fade_out_st:.2f}:d=0.40,"
                f"alimiter=limit=0.95[aout]"
            ),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(final_mp4),
        ],
        check=True,
    )
    print(
        f"[FINAL MP4 READY] {final_mp4} ({final_mp4.stat().st_size / 1024**2:.2f} MB)"
    )
    return final_mp4


def finish_v3_pipeline(target_sec: float | None = None) -> Path:
    raw = np.load(WORK_DIR / "fast_raw_frames.npy")
    silent_mp4 = WORK_DIR / "dragon_douyin_v3_silent_60fps.mp4"
    _, duration = render_speed_ramped_60fps(raw, silent_mp4, target_sec=target_sec)
    final_mp4 = generate_audio_and_mux(silent_mp4, duration)

    bundle_zip = Path("/content/dragon_douyin_v3_bundle.zip")
    pack_list = [
        final_mp4,
        silent_mp4,
        WORK_DIR / "sfx_dragon_fast.wav",
        WORK_DIR / "sfx_music_fast.wav",
        WORK_DIR / "sfx_accents_fast.wav",
        WORK_DIR / "fast_contact.jpg",
    ]
    with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in pack_list:
            if p.exists():
                zf.write(p, p.name)
                print(f"[ZIP] Packed {p.name} ({p.stat().st_size / 1024**2:.2f} MB)")
    print(f"[BUNDLE READY] {bundle_zip} ({bundle_zip.stat().st_size / 1024**2:.2f} MB)")
    return bundle_zip

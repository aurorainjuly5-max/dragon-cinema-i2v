"""Finish Route C 9:16 video: pure dyadic t=0.5 RIFE 60fps + 180-deg shutter + 3-layer Douyin audio + single-pass MP4."""

import gc
import inspect
import shutil
import subprocess
import sys
import urllib.request
import wave
import zipfile
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AudioLDMPipeline
from scipy.io import wavfile

WORK_DIR = Path("/content/douyin_v2")
RIFE_DIR = WORK_DIR / "Practical-RIFE"
BASE_FPS = 15.0


def _match_seam_stats(
    frame_f: np.ndarray, ref_f: np.ndarray, strength: float
) -> np.ndarray:
    """Subtle per-channel luminance/tone blend so relay boundary has zero exposure pop."""
    if strength <= 1e-4:
        return frame_f
    out = frame_f.copy()
    for ch in range(3):
        fm = float(frame_f[:, :, ch].mean())
        fs = float(frame_f[:, :, ch].std()) + 1e-4
        rm = float(ref_f[:, :, ch].mean())
        rs = float(ref_f[:, :, ch].std()) + 1e-4
        matched = (frame_f[:, :, ch] - fm) * (rs / fs) + rm
        out[:, :, ch] = frame_f[:, :, ch] * (1.0 - strength) + matched * strength
    return np.clip(out, 0.0, 255.0)


def stitch_raw_15fps(
    relay_idx: int, max_tail_trim: int = 6
) -> tuple[list[np.ndarray], int]:
    """Splice Pass 1[:relay_idx] + Pass 2[0:end], removing slow tail stall if present."""
    p1 = np.load(WORK_DIR / "pass1_frames.npy")
    p2 = np.load(WORK_DIR / "pass2_frames.npy")

    # Trim sluggish tail frames from Pass 2 if motion drops sharply at the very end
    p2_diffs = [
        float(np.mean(np.abs(p2[i].astype(np.float32) - p2[i - 1].astype(np.float32))))
        for i in range(1, len(p2))
    ]
    med_motion = float(np.median(p2_diffs))
    end_idx = len(p2)
    trimmed = 0
    while trimmed < max_tail_trim and end_idx > 24:
        if p2_diffs[end_idx - 2] < med_motion * 0.62:
            end_idx -= 1
            trimmed += 1
        else:
            break

    # Subtle 4-frame tone match on Pass 2 start toward Pass 1's relay frame
    ref_f = p1[relay_idx].astype(np.float32)
    p2_list = []
    for i in range(end_idx):
        fr = p2[i].astype(np.float32)
        if i < 4:
            w = (1.0 - i / 4.0) * 0.55
            fr = _match_seam_stats(fr, ref_f, w)
        p2_list.append(np.clip(fr, 0.0, 255.0).astype(np.uint8))

    combined = [p1[i] for i in range(relay_idx)] + p2_list
    print(
        f"[STITCH] P1={relay_idx}f + P2={len(p2_list)}f (trimmed {trimmed}f tail) "
        f"-> {len(combined)} raw frames @ {BASE_FPS}fps ({(len(combined) - 1) / BASE_FPS:.2f}s)"
    )
    return combined, relay_idx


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


def _rife_double_pure_midpoint(
    model, frames: list[np.ndarray], supports_ts: bool
) -> list[np.ndarray]:
    """Strictly 2x interpolate using ONLY timestep=0.5 (zero non-dyadic snapping!)."""
    device = torch.device("cuda")
    h, w = frames[0].shape[:2]
    pad_h = ((h - 1) // 64 + 1) * 64 - h
    pad_w = ((w - 1) // 64 + 1) * 64 - w

    def to_tensor(arr: np.ndarray) -> torch.Tensor:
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

    out = [frames[0]]
    with torch.no_grad():
        t_prev = to_tensor(frames[0])
        for i in range(1, len(frames)):
            t_cur = to_tensor(frames[i])
            mid = (
                model.inference(t_prev, t_cur, timestep=0.5)
                if supports_ts
                else model.inference(t_prev, t_cur)
            )
            out.append(to_np(mid))
            out.append(frames[i])
            t_prev = t_cur
    return out


def interpolate_dyadic_60fps_with_shutter(
    frames_15: list[np.ndarray], out_silent_mp4: Path
) -> tuple[int, float]:
    """Run pure t=0.5 RIFE (15->30->60->120fps) and 180-deg shutter blend to exact 60.0fps."""
    model = _load_rife_model()
    supports_ts = "timestep" in inspect.signature(model.inference).parameters
    print(f"[RIFE] Loaded RIFE v4.26 (supports_timestep={supports_ts})")

    f30 = _rife_double_pure_midpoint(model, frames_15, supports_ts)
    print(f"[RIFE] Stage 1 (15->30fps): {len(f30)} frames")
    f60 = _rife_double_pure_midpoint(model, f30, supports_ts)
    print(f"[RIFE] Stage 2 (30->60fps): {len(f60)} frames")
    del f30
    f120 = _rife_double_pure_midpoint(model, f60, supports_ts)
    print(f"[RIFE] Stage 3 (60->120fps for 180-deg shutter): {len(f120)} frames")
    del f60, model
    torch.cuda.empty_cache()
    gc.collect()

    # 180-degree cinema shutter blend from 120fps -> exact 60.0fps CFR
    n120 = len(f120)
    n60 = (n120 + 1) // 2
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
    for k in range(n60):
        idx = 2 * k
        im_prev = f120[max(0, idx - 1)].astype(np.float32)
        im_cur = f120[idx].astype(np.float32)
        im_next = f120[min(n120 - 1, idx + 1)].astype(np.float32)
        blended = np.clip(
            0.18 * im_prev + 0.64 * im_cur + 0.18 * im_next, 0.0, 255.0
        ).astype(np.uint8)
        writer.append_data(blended)

        small = blended[::8, ::8, :].astype(np.float32)
        if prev_small is not None:
            diffs.append(float(np.mean(np.abs(small - prev_small))))
        prev_small = small

    writer.close()
    del f120
    gc.collect()

    arr = np.array(diffs)
    mod4 = [round(float(arr[r::4].mean()), 3) for r in range(4)]
    mod5 = [round(float(arr[r::5].mean()), 3) for r in range(5)]
    u4 = min(mod4) / (max(mod4) + 1e-6)
    u5 = min(mod5) / (max(mod5) + 1e-6)
    dur = n60 / 60.0
    print(
        f"[RIFE DONE] {out_silent_mp4.name}: {n60}f @ 60.0fps ({dur:.2f}s) | "
        f"mod4={mod4} (unif={u4:.3f}) | mod5={mod5} (unif={u5:.3f}) | min_MAE={arr.min():.3f}"
    )
    return n60, dur


def _fft_bandpass(sig: np.ndarray, sr: int, f_lo: float, f_hi: float) -> np.ndarray:
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(len(sig), 1.0 / sr)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    return np.fft.irfft(spec * mask, n=len(sig)).astype(np.float32)


def _synth_douyin_accents(
    out_wav: Path, duration: float, relay_s: float, sr: int = 48000
):
    """Synthesize punchy stereo opening slam + relay cloud-break whoosh + climax swell."""
    n = round(duration * sr)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(2026)
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    events = [
        (0.18, 0.34, 60.0, 26.0, 0.95, True),  # 0.18s Douyin hook slam!
        (relay_s, 0.62, 48.0, 25.0, 0.85, False),  # Relay cloud-break acceleration
        (
            max(relay_s + 1.8, duration - 1.5),
            0.72,
            42.0,
            28.0,
            0.65,
            True,
        ),  # Castle climb
    ]
    for peak_t, width, f_hi, f_lo, gain, pan_lr in events:
        env = np.exp(-(((t - peak_t) / width) ** 2))
        n_lo = _fft_bandpass(rng.standard_normal(n).astype(np.float32), sr, 75.0, 420.0)
        n_hi = _fft_bandpass(
            rng.standard_normal(n).astype(np.float32), sr, 380.0, 1650.0
        )
        rise = np.clip((t - (peak_t - width * 1.3)) / (width * 2.1), 0.0, 1.0)
        whoosh = (n_lo * 1.25 + n_hi * (0.20 + 0.55 * rise)) * env * gain

        sub_t = t - (peak_t + 0.04)
        sub_env = np.exp(-np.clip(sub_t, 0.0, 10.0) / 0.42) * (sub_t >= 0.0)
        inst_f = f_lo + (f_hi - f_lo) * np.exp(-np.clip(sub_t, 0.0, 10.0) / 0.24)
        sub_drop = np.sin(2.0 * np.pi * np.cumsum(inst_f) / sr) * sub_env * 0.65 * gain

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


def generate_audio_and_mux(silent_mp4: Path, duration: float, relay_s: float) -> Path:
    """Generate AudioLDM SFX + Score + procedural accents and single-pass copy-mux MP4."""
    sfx_wav = WORK_DIR / "sfx_dragon.wav"
    music_wav = WORK_DIR / "sfx_music.wav"
    accents_wav = WORK_DIR / "sfx_accents.wav"
    final_mp4 = WORK_DIR / "dragon_douyin_9x16_60fps.mp4"

    _synth_douyin_accents(accents_wav, duration + 0.4, relay_s)

    print(f"[AUDIO] Loading AudioLDM ({duration + 0.4:.2f}s)...")
    pipe = AudioLDMPipeline.from_pretrained(
        "cvssp/audioldm-s-full-v2", torch_dtype=torch.float16
    ).to("cuda")

    sfx = pipe(
        "Fierce colossal dragon roaring immediately, thunderous heavy leather wing flaps whooshing powerfully through high alpine winds, dramatic blockbuster movie sound effects",
        negative_prompt="low quality, speech, talking, vocals, static glitch, silence",
        audio_length_in_s=duration + 0.4,
        num_inference_steps=80,
        generator=torch.Generator("cuda").manual_seed(901),
    ).audios[0]
    wavfile.write(str(sfx_wav), rate=16000, data=np.clip(sfx, -1.0, 1.0))

    music = pipe(
        "Intense epic fantasy movie trailer orchestral music, immediate deep brass hit building rapidly with soaring strings and war drums into a triumphant sunrise climax",
        negative_prompt="low quality, pop beat, vocals, singing, speech, slow ambient",
        audio_length_in_s=duration + 0.4,
        num_inference_steps=80,
        generator=torch.Generator("cuda").manual_seed(902),
    ).audios[0]
    wavfile.write(str(music_wav), rate=16000, data=np.clip(music, -1.0, 1.0))

    del pipe
    torch.cuda.empty_cache()
    gc.collect()

    fade_out_st = max(0.0, duration - 0.65)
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
                f"[1:a]aresample=48000,volume=1.18[a1];"
                f"[2:a]aresample=48000,volume=0.56[a2];"
                f"[3:a]aresample=48000,volume=0.68[a3];"
                f"[a1][a2][a3]amix=inputs=3:duration=first:dropout_transition=1,"
                f"afade=t=in:st=0:d=0.10,afade=t=out:st={fade_out_st:.2f}:d=0.60,"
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


def finish_pipeline(relay_idx: int) -> Path:
    """Run full finish pipeline (stitch -> dyadic 60fps -> 3-layer audio -> zip bundle)."""
    frames_15, relay_pos = stitch_raw_15fps(relay_idx)
    silent_mp4 = WORK_DIR / "dragon_douyin_silent_60fps.mp4"
    _, duration = interpolate_dyadic_60fps_with_shutter(frames_15, silent_mp4)
    final_mp4 = generate_audio_and_mux(silent_mp4, duration, relay_pos / BASE_FPS)

    bundle_zip = Path("/content/dragon_douyin_9x16_bundle.zip")
    pack_list = [
        final_mp4,
        silent_mp4,
        WORK_DIR / "sfx_dragon.wav",
        WORK_DIR / "sfx_music.wav",
        WORK_DIR / "sfx_accents.wav",
        WORK_DIR / "relay_frame.png",
        WORK_DIR / "pass1_contact.jpg",
        WORK_DIR / "pass2_contact.jpg",
        WORK_DIR / "relay_seam_strip.jpg",
    ]
    with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in pack_list:
            if p.exists():
                zf.write(p, p.name)
                print(f"[ZIP] Packed {p.name} ({p.stat().st_size / 1024**2:.2f} MB)")
    print(f"[BUNDLE READY] {bundle_zip} ({bundle_zip.stat().st_size / 1024**2:.2f} MB)")
    return bundle_zip

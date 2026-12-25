"""Generate a seamless unbroken one-take Wan2.2-TI2V-5B dragon video with layered cinema SFX."""

import subprocess
import urllib.request
from pathlib import Path

import imageio
import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from PIL import Image
from scipy import signal
from scipy.io import wavfile

OUT_DIR = Path("/content/onetake")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BASE_URL = "https://raw.githubusercontent.com/aurorainjuly5-max/dragon-cinema-i2v/main"


def ensure_start_image() -> Path:
    img_path = Path("/content/shot1_dragon_eye.jpg")
    if not img_path.exists():
        urllib.request.urlretrieve(f"{BASE_URL}/shot1_dragon_eye.jpg", str(img_path))
    return img_path


def to_uint8_frame(frame) -> np.ndarray:
    """Convert a pipeline frame (PIL Image or float/uint8 ndarray) to uint8 RGB."""
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return arr


def generate_one_take_video(
    start_img_path: Path, width: int, height: int, fps: int = 24
):
    model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanImageToVideoPipeline.from_pretrained(
        model_id, vae=vae, torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload()

    # Smooth continuous unbroken camera progression — each segment starts from exact last frame of previous
    prompts = [
        (
            "Continuous unbroken single-take cinema camera smoothly pulling far back from the colossal "
            "dragon's glowing molten-gold eye as the dragon opens its jaws in a ferocious roar, "
            "revealing its entire massive obsidian horned head, armored neck, and broad shoulders "
            "emerging through golden sunlit morning clouds, wind rushing past scales, smooth fluid dolly back, "
            "blockbuster VFX feature film, 24fps, no cuts."
        ),
        (
            "Continuous unbroken single-take aerial camera continuing to pull smoothly backward and swing "
            "gracefully around the giant obsidian dragon as it powerfully beats its huge crimson-amber "
            "translucent wings, soaring forward across a vast sunlit sea of billowing golden clouds and "
            "jagged snow-capped alpine mountains, warm sunrise rays piercing through the wing membranes, "
            "epic fluid motion, photorealistic VFX film, no cuts."
        ),
        (
            "Continuous unbroken single-take aerial chase camera gliding smoothly behind the soaring "
            "black-and-crimson dragon as it banks gracefully and flaps powerfully straight ahead, "
            "revealing a grand medieval gothic fantasy castle with tall dark spires, warm glowing golden "
            "windows, and a long arched stone viaduct bridge rising majestically above the sunlit sunrise "
            "cloud sea, drifting mist and god rays, epic movie finale, no cuts."
        ),
    ]
    negative_prompt = (
        "scene cut, jump cut, hard transition, crossfade, dissolve, static, frozen, blurry, "
        "distorted anatomy, extra wings, extra heads, deformed claws, cartoon, low poly, "
        "plastic, clay, overexposed, flickering, text, watermark, subtitles"
    )

    cur_img = (
        Image.open(start_img_path)
        .convert("RGB")
        .resize((width, height), Image.Resampling.LANCZOS)
    )
    all_frames = []

    for idx, prompt in enumerate(prompts, start=1):
        print(
            f"=== Generating seamless segment {idx}/3 ({width}x{height}, 81 frames) ==="
        )
        gen = torch.Generator(device="cpu").manual_seed(2025 + idx)
        seg_frames = pipe(
            image=cur_img,
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_frames=81,
            num_inference_steps=40,
            guidance_scale=5.0,
            generator=gen,
        ).frames[0]

        np_frames = [to_uint8_frame(fr) for fr in seg_frames]
        # Drop duplicate first frame on chained segments for truly zero-pause motion
        all_frames.extend(np_frames if idx == 1 else np_frames[1:])

        last_path = OUT_DIR / f"seg{idx}_last.png"
        Image.fromarray(np_frames[-1]).save(last_path)
        cur_img = Image.fromarray(np_frames[-1]).resize(
            (width, height), Image.Resampling.LANCZOS
        )
        torch.cuda.empty_cache()
        print(
            f"Saved segment {idx} last frame: {last_path} (total frames: {len(all_frames)})"
        )

    del pipe, vae
    torch.cuda.empty_cache()

    silent_mp4 = OUT_DIR / "dragon_onetake_silent.mp4"
    imageio.mimwrite(
        str(silent_mp4),
        all_frames,
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=16,
    )
    duration = len(all_frames) / fps
    print(
        f"Silent one-take saved: {silent_mp4} ({len(all_frames)} frames, {duration:.2f}s)"
    )
    return silent_mp4, duration


def _try_audioldm_sfx(duration: float, out_sfx: Path, out_music: Path) -> bool:
    """Attempt neural SFX + epic score via AudioLDM (no GPT2 dependency)."""
    try:
        from diffusers import AudioLDMPipeline

        print("Trying AudioLDM (CLAP-only) for neural dragon SFX & score...")
        pipe = AudioLDMPipeline.from_pretrained(
            "cvssp/audioldm-s-full-v2", torch_dtype=torch.float16
        )
        pipe = pipe.to("cuda")
        gen = torch.Generator("cuda").manual_seed(77)

        sfx_audio = pipe(
            "Colossal dragon roaring fiercely, heavy giant leather wing flaps whooshing, rushing mountain wind, cinematic movie sound effect",
            negative_prompt="low quality, speech, talking, vocals, static glitch",
            audio_length_in_s=duration,
            num_inference_steps=80,
            generator=gen,
        ).audios[0]
        wavfile.write(str(out_sfx), rate=16000, data=np.clip(sfx_audio, -1.0, 1.0))

        music_audio = pipe(
            "Epic fantasy orchestral trailer music, majestic brass horns and sweeping strings crescendo, soaring sunrise climax",
            negative_prompt="low quality, pop beat, vocals, singing, speech",
            audio_length_in_s=duration,
            num_inference_steps=80,
            generator=torch.Generator("cuda").manual_seed(88),
        ).audios[0]
        wavfile.write(str(out_music), rate=16000, data=np.clip(music_audio, -1.0, 1.0))

        del pipe
        torch.cuda.empty_cache()
        print("AudioLDM neural SFX & score generated successfully!")
        return True
    except (
        ImportError,
        RuntimeError,
        ValueError,
        OSError,
        AttributeError,
        TypeError,
    ) as exc:
        print(f"AudioLDM unavailable ({exc}); using procedural cinema audio engine.")
        return False


def _synthesize_procedural_cinema_audio(
    duration: float, out_wav: Path, sr: int = 48000
):
    """Rich layered procedural cinema soundtrack: wind, dragon roar, wing whooshes, brass swell."""
    n = int(duration * sr)
    t = np.linspace(0.0, duration, n, endpoint=False)
    rng = np.random.default_rng(42)

    # 1. Rushing high-altitude wind bed (bandpassed stereo pink-ish noise)
    def make_wind(seed_offset: int):
        r = np.random.default_rng(100 + seed_offset)
        w = r.standard_normal(n)
        sos = signal.butter(4, [110, 620], btype="bandpass", fs=sr, output="sos")
        filtered = signal.sosfilt(sos, w)
        swell = 0.55 + 0.45 * np.sin(2.0 * np.pi * 0.14 * t + seed_offset * 0.7)
        return filtered * swell * 0.24

    left = make_wind(0)
    right = make_wind(1)

    # 2. Deep ferocious dragon roar near 1.0s - 3.6s
    roar_env = np.exp(-(((t - 2.1) / 0.95) ** 2)) * (t > 0.7) * (t < 4.2)
    f0 = 78.0 - 18.0 * np.clip((t - 1.0) / 2.5, 0.0, 1.0)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    roar_tone = (
        0.55 * np.sin(phase)
        + 0.35 * np.sin(phase * 2.02 + 0.3)
        + 0.22 * np.sin(phase * 3.01)
    )
    gravel = signal.sosfilt(
        signal.butter(3, [180, 1400], btype="bandpass", fs=sr, output="sos"),
        rng.standard_normal(n),
    )
    roar = np.tanh((roar_tone + gravel * 1.45) * 1.8) * roar_env * 0.55
    left += roar
    right += roar * 0.94

    # 3. Heavy rhythmic leather wing-flap whooshes synced across the flight
    flap_times = [2.6, 4.1, 5.6, 7.1, 8.6]
    whoosh_sos = signal.butter(3, [90, 520], btype="bandpass", fs=sr, output="sos")
    for i, ft in enumerate(flap_times):
        env = np.exp(-(((t - ft) / 0.30) ** 2))
        burst = signal.sosfilt(whoosh_sos, rng.standard_normal(n)) * env * 0.95
        thump = np.sin(2.0 * np.pi * 46.0 * (t - ft)) * env * 0.38
        pan = 0.65 if i % 2 == 0 else 0.35
        left += (burst + thump) * (0.6 + pan * 0.4)
        right += (burst + thump) * (1.0 - pan * 0.4)

    # 4. Majestic orchestral D-minor-to-major brass/strings swell peaking at castle reveal
    swell_env = np.clip((t - 2.0) / 5.5, 0.0, 1.0) ** 1.4
    freqs = [73.42, 110.0, 146.83, 220.0, 293.66]  # D2 A2 D3 A3 D4 epic drone
    pad = np.zeros(n)
    for fi, freq in enumerate(freqs):
        det = 1.0 + (fi - 2) * 0.0018
        pad += (0.35 / (fi * 0.55 + 1.0)) * (
            np.sin(2.0 * np.pi * freq * t) + 0.45 * np.sin(2.0 * np.pi * freq * det * t)
        )
    pad_filt = signal.sosfilt(
        signal.butter(3, 950, btype="lowpass", fs=sr, output="sos"), pad
    )
    music = pad_filt * (0.14 + 0.34 * swell_env)
    left += music
    right += music

    stereo = np.stack([left, right], axis=1)
    # Soft fade-in (0.35s) and fade-out (0.8s)
    fade_in = int(0.35 * sr)
    fade_out = int(0.8 * sr)
    stereo[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    stereo[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None]
    peak = np.max(np.abs(stereo)) + 1e-6
    stereo = (stereo / peak * 0.90 * 32767.0).astype(np.int16)
    wavfile.write(str(out_wav), rate=sr, data=stereo)
    print(f"Procedural cinema audio saved: {out_wav}")


def mux_final_video(silent_mp4: Path, duration: float) -> Path:
    final_mp4 = Path("/content/dragon_onetake_sfx_final.mp4")
    sfx_wav = OUT_DIR / "sfx_dragon.wav"
    music_wav = OUT_DIR / "sfx_music.wav"
    proc_wav = OUT_DIR / "cinema_mix.wav"

    used_neural = _try_audioldm_sfx(duration, sfx_wav, music_wav)
    if used_neural:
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
                "-filter_complex",
                "[1:a]volume=1.15[a1];[2:a]volume=0.52[a2];[a1][a2]amix=inputs=2:duration=first:dropout_transition=2,alimiter=limit=0.95[aout]",
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-shortest",
                str(final_mp4),
            ],
            check=True,
        )
    else:
        _synthesize_procedural_cinema_audio(duration, proc_wav)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(silent_mp4),
                "-i",
                str(proc_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-shortest",
                str(final_mp4),
            ],
            check=True,
        )
    print(
        f"FINAL ONE-TAKE + SFX MP4 READY: {final_mp4} ({final_mp4.stat().st_size / 1024**2:.2f} MB)"
    )
    return final_mp4


def main():
    silent_mp4 = OUT_DIR / "dragon_onetake_silent.mp4"
    if silent_mp4.exists() and silent_mp4.stat().st_size > 100_000:
        reader = imageio.get_reader(str(silent_mp4))
        meta = reader.get_meta_data()
        fps = float(meta.get("fps", 24.0))
        n_frames = reader.count_frames()
        reader.close()
        duration = n_frames / fps
        print(
            f"Reusing existing one-take video: {silent_mp4} ({n_frames} frames, {duration:.2f}s)"
        )
    else:
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / 1024**3
        print(f"GPU: {props.name} ({vram_gb:.1f} GB VRAM)")
        width, height = (1280, 704) if vram_gb >= 36 else (832, 480)
        start_img = ensure_start_image()
        silent_mp4, duration = generate_one_take_video(start_img, width, height, fps=24)
    mux_final_video(silent_mp4, duration)


if __name__ == "__main__":
    main()

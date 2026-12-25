"""Regenerate Shot 3 with powerful wing-flapping & high-altitude soaring, splice seamlessly, add SFX, and RIFE 60fps."""

import inspect
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from PIL import Image

WORK_DIR = Path("/content/shot3_soar")
WORK_DIR.mkdir(parents=True, exist_ok=True)
SILENT_PREV = Path("/content/flf2v_bridge/dragon_exact_seamless_silent.mp4")
SFX_WAV = Path("/content/flf2v_bridge/sfx_dragon.wav")
MUSIC_WAV = Path("/content/flf2v_bridge/sfx_music.wav")
RIFE_DIR = Path("/content/rife_smooth/Practical-RIFE")
OUT_24 = Path("/content/dragon_soar_high_24fps.mp4")
OUT_60 = Path("/content/dragon_soar_high_60fps_final.mp4")


def to_uint8_frame(frame) -> np.ndarray:
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return arr


def generate_shot3_soar_high(
    start_frame_rgb: np.ndarray, width: int, height: int
) -> list[np.ndarray]:
    """Generate Shot 3 (81 frames) with dramatic full-stroke wingbeats and triumphant upward climb."""
    model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    print(f"Loading {model_id} from cache for Shot 3 (振翅高飞)...")
    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanImageToVideoPipeline.from_pretrained(
        model_id, vae=vae, torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload()

    start_pil = (
        Image.fromarray(start_frame_rgb)
        .convert("RGB")
        .resize((width, height), Image.Resampling.LANCZOS)
    )
    prompt = (
        "Dynamic epic aerial chase shot of the colossal black-and-crimson dragon vigorously and powerfully "
        "flapping its massive translucent crimson-amber wings up and down in huge deep full-stroke wingbeats, "
        "sweeping its wings high above its back and driving them forcefully downward to generate mighty lift, "
        "surging steeply upward and soaring high into the radiant golden sunrise sky high above the tall spires "
        "of the medieval gothic castle and arched stone bridge, clouds billowing dramatically beneath the wing "
        "downwash, muscular tail whipping as the dragon climbs majestically toward the bright rising sun, "
        "camera tilting gracefully upward to follow its triumphant ascent, photorealistic IMAX feature film VFX, 24fps."
    )
    negative_prompt = (
        "gliding, stiff wings, motionless wings, frozen wings, static wings, flat flight, diving down, falling, "
        "scene cut, jump cut, blurry, distorted anatomy, extra wings, extra heads, deformed claws, "
        "cartoon, low poly, flickering, text, watermark"
    )

    print(f"Generating Shot 3 soaring clip ({width}x{height}, 81 frames, 45 steps)...")
    gen = torch.Generator(device="cpu").manual_seed(777)
    out = pipe(
        image=start_pil,
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=81,
        num_inference_steps=45,
        guidance_scale=5.5,
        generator=gen,
    ).frames[0]

    frames = [to_uint8_frame(fr) for fr in out]
    del pipe, vae
    torch.cuda.empty_cache()

    clip3_path = WORK_DIR / "clip3_soar_high.mp4"
    imageio.mimwrite(
        str(clip3_path), frames, fps=24, codec="libx264", quality=8, macro_block_size=16
    )
    print(f"Saved Shot 3 clip: {clip3_path} ({len(frames)} frames)")
    return frames


def _ensure_rife_model():
    train_log = RIFE_DIR / "train_log"
    if not RIFE_DIR.exists():
        RIFE_DIR.parent.mkdir(parents=True, exist_ok=True)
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


def interpolate_to_60fps_rife(
    frames_24: list[np.ndarray], src_fps: float = 24.0, dst_fps: float = 60.0
) -> Path | None:
    """True neural RIFE v4.26 arbitrary-timestep interpolation (24fps -> exact 60.0fps) on GPU."""
    try:
        model = _ensure_rife_model()
        sig = inspect.signature(model.inference)
        supports_timestep = "timestep" in sig.parameters
        print(f"Loaded RIFE v4.26 on CUDA (supports_timestep={supports_timestep})")

        device = torch.device("cuda")
        h, w = frames_24[0].shape[:2]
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

        n_src = len(frames_24)
        duration = (n_src - 1) / src_fps
        n_dst = round(duration * dst_fps) + 1
        out_silent = WORK_DIR / "rife_60fps_silent.mp4"

        writer = imageio.get_writer(
            str(out_silent),
            fps=dst_fps,
            codec="libx264",
            quality=None,
            output_params=["-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p"],
            macro_block_size=16,
        )
        cached_idx = -1
        t0 = t1 = None

        with torch.no_grad():
            for k in range(n_dst):
                pos = min(k * (src_fps / dst_fps), n_src - 1.0)
                idx = min(int(pos), n_src - 2)
                frac = pos - idx

                if frac < 1e-4:
                    writer.append_data(frames_24[idx])
                elif frac > 1.0 - 1e-4:
                    writer.append_data(frames_24[idx + 1])
                else:
                    if idx != cached_idx:
                        t0 = to_tensor(frames_24[idx])
                        t1 = to_tensor(frames_24[idx + 1])
                        cached_idx = idx
                    if supports_timestep:
                        mid = model.inference(t0, t1, timestep=float(frac))
                    else:
                        mid = model.inference(t0, t1)
                    writer.append_data(to_np(mid))

        writer.close()
        del model
        torch.cuda.empty_cache()
        print(
            f"RIFE v4.26 60fps interpolation complete: {out_silent} ({n_dst} frames @ {dst_fps}fps)"
        )
        return out_silent
    except (
        ImportError,
        RuntimeError,
        OSError,
        ValueError,
        AttributeError,
        TypeError,
    ) as exc:
        print(
            f"RIFE v4.26 direct inference unavailable ({exc}); will use FFmpeg minterpolate fallback."
        )
        return None


def mux_audio(video_in: Path, video_out: Path, duration: float):
    fade_out_start = max(0.0, duration - 0.85)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_in),
            "-i",
            str(SFX_WAV),
            "-i",
            str(MUSIC_WAV),
            "-filter_complex",
            (
                f"[1:a]volume=1.18[a1];[2:a]volume=0.52[a2];"
                f"[a1][a2]amix=inputs=2:duration=first:dropout_transition=2,"
                f"afade=t=in:st=0:d=0.3,afade=t=out:st={fade_out_start:.2f}:d=0.8,"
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
            "-movflags",
            "+faststart",
            "-shortest",
            str(video_out),
        ],
        check=True,
    )


def main():
    assert SILENT_PREV.exists(), f"Missing {SILENT_PREV}"
    assert SFX_WAV.exists() and MUSIC_WAV.exists(), "Missing AudioLDM WAV tracks"

    reader = imageio.get_reader(str(SILENT_PREV))
    prev_frames = [np.asarray(fr, dtype=np.uint8) for fr in reader]
    reader.close()
    h, w = prev_frames[0].shape[:2]
    print(f"Loaded previous seamless video: {len(prev_frames)} frames ({w}x{h})")

    # Frames 0..223 = clip1 (81) + Bridge A (31) + clip2 (81) + Bridge B (31) = 224 frames
    # Frame 224 is the exact landing frame of Bridge B (shot3_dragon_castle.jpg)
    prefix_frames = prev_frames[:224]
    shot3_start = prev_frames[224]

    new_shot3 = generate_shot3_soar_high(shot3_start, w, h)
    all_24 = prefix_frames + new_shot3
    duration = len(all_24) / 24.0

    silent_24 = WORK_DIR / "dragon_soar_high_24_silent.mp4"
    imageio.mimwrite(
        str(silent_24),
        all_24,
        fps=24,
        codec="libx264",
        quality=None,
        output_params=["-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"],
        macro_block_size=16,
    )
    mux_audio(silent_24, OUT_24, duration)
    print(f"24fps master saved: {OUT_24} ({len(all_24)} frames, {duration:.2f}s)")

    rife_silent = interpolate_to_60fps_rife(all_24, src_fps=24.0, dst_fps=60.0)
    if rife_silent is not None:
        mux_audio(rife_silent, OUT_60, duration)
        engine = "RIFE v4.26 Neural Direct (exact 60fps)"
    else:
        print("Running FFmpeg motion-compensated minterpolate -> 60fps...")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(OUT_24),
                "-vf",
                "minterpolate=fps=60:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(OUT_60),
            ],
            check=True,
        )
        engine = "FFmpeg minterpolate (optical-flow -> 60fps)"

    print(f"ENGINE USED: {engine}")
    print(
        f"FINAL SOARING 60FPS MP4 READY: {OUT_60} ({OUT_60.stat().st_size / 1024**2:.2f} MB)"
    )


if __name__ == "__main__":
    main()

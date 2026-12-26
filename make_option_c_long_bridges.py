"""Generate Option C long 61-frame FLF2V-14B bridges with endpoint color-matching, RIFE v4.26 60fps, and 15.1s AudioLDM."""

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
from diffusers import AudioLDMPipeline, AutoencoderKLWan, WanImageToVideoPipeline
from PIL import Image
from scipy.io import wavfile
from transformers import CLIPVisionModel

BASE_URL = "https://raw.githubusercontent.com/aurorainjuly5-max/dragon-cinema-i2v/main"
WORK_DIR = Path("/content/option_c")
WORK_DIR.mkdir(parents=True, exist_ok=True)
RIFE_DIR = WORK_DIR / "Practical-RIFE"
BUNDLE_ZIP = Path("/content/option_c_bridges_bundle.zip")

TARGET_W, TARGET_H = 1280, 704
FLF_W, FLF_H = 1280, 720
BRIDGE_FRAMES_24 = 61  # 2.54s @ 24fps (nearly 2x longer than previous 33 frames!)
BRIDGE_STEPS = 45


def download_boundaries() -> dict[str, Path]:
    paths = {}
    for name in ("c1_last.png", "c2_first.png", "c2_last.png", "c3_first.png"):
        p = WORK_DIR / name
        url = f"{BASE_URL}/boundaries/{name}"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, str(p))
        assert p.exists() and p.stat().st_size > 10_000, f"Failed downloading {name}"
        paths[name] = p
    return paths


def to_uint8_frame(frame) -> np.ndarray:
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return arr


def _match_color_stats(
    frame_f: np.ndarray, ref_f: np.ndarray, strength: float
) -> np.ndarray:
    """Smooth per-channel mean/std color transfer to erase Wan2.1 vs Wan2.2 seam tone shifts."""
    if strength <= 1e-4:
        return frame_f
    out = frame_f.copy()
    for ch in range(3):
        f_mean = float(frame_f[:, :, ch].mean())
        f_std = float(frame_f[:, :, ch].std()) + 1e-4
        r_mean = float(ref_f[:, :, ch].mean())
        r_std = float(ref_f[:, :, ch].std()) + 1e-4
        matched = (frame_f[:, :, ch] - f_mean) * (r_std / f_std) + r_mean
        out[:, :, ch] = frame_f[:, :, ch] * (1.0 - strength) + matched * strength
    return np.clip(out, 0.0, 255.0)


def apply_endpoint_color_match(
    frames: list[np.ndarray],
    start_ref: np.ndarray,
    end_ref: np.ndarray,
    blend_len: int = 12,
) -> list[np.ndarray]:
    """Blend start/end frame statistics seamlessly into adjacent Wan2.2 master clips."""
    n = len(frames)
    s_ref = start_ref.astype(np.float32)
    e_ref = end_ref.astype(np.float32)
    out = []
    for i, fr in enumerate(frames):
        ff = fr.astype(np.float32)
        if i < blend_len:
            w = 0.5 * (1.0 + np.cos(np.pi * i / blend_len))
            ff = _match_color_stats(ff, s_ref, float(w) * 0.85)
        if i >= n - blend_len:
            w = 0.5 * (1.0 + np.cos(np.pi * (n - 1 - i) / blend_len))
            ff = _match_color_stats(ff, e_ref, float(w) * 0.85)
        out.append(np.clip(ff, 0.0, 255.0).astype(np.uint8))
    return out


def generate_long_bridges(
    b_paths: dict[str, Path],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    model_id = "Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers"
    print(f"Loading {model_id} ...")
    image_encoder = CLIPVisionModel.from_pretrained(
        model_id, subfolder="image_encoder", torch_dtype=torch.float32
    )
    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanImageToVideoPipeline.from_pretrained(
        model_id,
        vae=vae,
        image_encoder=image_encoder,
        torch_dtype=torch.bfloat16,
    )
    pipe.enable_model_cpu_offload()

    neg = (
        "scene cut, jump cut, hard transition, crossfade, dissolve, sudden warp, morph glitch, "
        "static, blurry, distorted anatomy, extra wings, extra heads, deformed claws, cartoon, flickering, text, watermark"
    )

    def run_bridge(
        model_pipe, tag: str, p_a: Path, p_b: Path, prompt: str, seed: int
    ) -> list[np.ndarray]:
        print(
            f"=== Generating {tag} ({FLF_W}x{FLF_H}, {BRIDGE_FRAMES_24} frames, {BRIDGE_STEPS} steps) ==="
        )
        pil_a = (
            Image.open(p_a)
            .convert("RGB")
            .resize((FLF_W, FLF_H), Image.Resampling.LANCZOS)
        )
        pil_b = (
            Image.open(p_b)
            .convert("RGB")
            .resize((FLF_W, FLF_H), Image.Resampling.LANCZOS)
        )
        gen = torch.Generator(device="cpu").manual_seed(seed)
        raw = model_pipe(
            image=pil_a,
            last_image=pil_b,
            prompt=prompt,
            negative_prompt=neg,
            height=FLF_H,
            width=FLF_W,
            num_frames=BRIDGE_FRAMES_24,
            num_inference_steps=BRIDGE_STEPS,
            guidance_scale=5.0,
            generator=gen,
        ).frames[0]

        resized = [
            np.array(
                Image.fromarray(to_uint8_frame(fr)).resize(
                    (TARGET_W, TARGET_H), Image.Resampling.LANCZOS
                ),
                dtype=np.uint8,
            )
            for fr in raw
        ]
        ref_a = np.array(
            Image.open(p_a)
            .convert("RGB")
            .resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
        )
        ref_b = np.array(
            Image.open(p_b)
            .convert("RGB")
            .resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
        )
        matched = apply_endpoint_color_match(resized, ref_a, ref_b, blend_len=12)
        torch.cuda.empty_cache()
        print(f"Finished {tag}: {len(matched)} color-matched frames")
        return matched

    prompt_a = (
        "Gradual, majestic unbroken aerial camera dolly pullback soaring smoothly backward through swirling golden "
        "sunlit clouds, unhurriedly pulling away from the roaring obsidian dragon's head to smoothly reveal its full "
        "muscular body and enormous outstretched amber-veined wings beating gracefully above a sunlit cloud sea and "
        "snow-capped alpine peaks, consistent dark obsidian scales and golden hour lighting, fluid natural flight, no cuts."
    )
    prompt_b = (
        "Gradual, majestic unbroken aerial camera orbit sweeping smoothly in a wide cinematic arc around the soaring "
        "obsidian-and-crimson dragon as blazing sunrise light gleams behind its wing ribs and snow-capped peaks, "
        "gliding effortlessly behind the dragon's back to reveal a grand medieval gothic fantasy castle with tall dark "
        "spires, glowing golden windows, and an arched stone viaduct bridge rising out of sunlit clouds ahead, fluid motion, no cuts."
    )

    bridge_a = run_bridge(
        pipe,
        "Bridge A Long (clip1 -> clip2)",
        b_paths["c1_last.png"],
        b_paths["c2_first.png"],
        prompt_a,
        seed=501,
    )
    bridge_b = run_bridge(
        pipe,
        "Bridge B Long (clip2 -> clip3)",
        b_paths["c2_last.png"],
        b_paths["c3_first.png"],
        prompt_b,
        seed=502,
    )

    del pipe, vae, image_encoder
    torch.cuda.empty_cache()
    return bridge_a, bridge_b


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


def interpolate_bridge_to_60fps(model, frames_24: list[np.ndarray], out_mp4: Path):
    """Interpolate a 61-frame 24fps bridge to exact 60.0fps via RIFE v4.26 and drop outer endpoints."""
    sig = inspect.signature(model.inference)
    supports_timestep = "timestep" in sig.parameters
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
    duration = (n_src - 1) / 24.0
    n_dst = (
        round(duration * 60.0) + 1
    )  # 151 frames including endpoints; interior = [1:-1] = 149 frames

    writer = imageio.get_writer(
        str(out_mp4),
        fps=60.0,
        codec="libx264",
        quality=None,
        output_params=["-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p"],
        macro_block_size=16,
    )
    cached_idx = -1
    t0 = t1 = None
    written = 0

    with torch.no_grad():
        for k in range(
            1, n_dst - 1
        ):  # Skip k=0 and k=n_dst-1 (exact duplicates of clip endpoints)
            pos = min(k * (24.0 / 60.0), n_src - 1.0)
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
                mid = (
                    model.inference(t0, t1, timestep=float(frac))
                    if supports_timestep
                    else model.inference(t0, t1)
                )
                writer.append_data(to_np(mid))
            written += 1

    writer.close()
    print(
        f"Saved RIFE 60fps interior bridge: {out_mp4.name} ({written} frames @ 60fps)"
    )


def generate_audioldm_15s(duration: float, out_sfx: Path, out_music: Path):
    print(f"Generating fresh AudioLDM dragon SFX & epic score ({duration:.2f}s) ...")
    pipe = AudioLDMPipeline.from_pretrained(
        "cvssp/audioldm-s-full-v2", torch_dtype=torch.float16
    )
    pipe = pipe.to("cuda")

    sfx = pipe(
        "Colossal dragon roaring fiercely in high clouds, mighty heavy leather wing flaps whooshing powerfully, rushing alpine wind, blockbuster movie foley sound effect",
        negative_prompt="low quality, speech, talking, vocals, static glitch",
        audio_length_in_s=duration,
        num_inference_steps=80,
        generator=torch.Generator("cuda").manual_seed(77),
    ).audios[0]
    wavfile.write(str(out_sfx), rate=16000, data=np.clip(sfx, -1.0, 1.0))

    music = pipe(
        "Epic fantasy orchestral film trailer music, majestic deep brass horns and sweeping strings triumphant sunrise crescendo, soaring finale",
        negative_prompt="low quality, pop beat, vocals, singing, speech",
        audio_length_in_s=duration,
        num_inference_steps=80,
        generator=torch.Generator("cuda").manual_seed(88),
    ).audios[0]
    wavfile.write(str(out_music), rate=16000, data=np.clip(music, -1.0, 1.0))

    del pipe
    torch.cuda.empty_cache()


def main():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB VRAM)")
    b_paths = download_boundaries()
    bridge_a, bridge_b = generate_long_bridges(b_paths)

    rife = _load_rife_model()
    ba_mp4 = WORK_DIR / "bridgeA_long_60fps.mp4"
    bb_mp4 = WORK_DIR / "bridgeB_long_60fps.mp4"
    interpolate_bridge_to_60fps(rife, bridge_a, ba_mp4)
    interpolate_bridge_to_60fps(rife, bridge_b, bb_mp4)
    del rife
    torch.cuda.empty_cache()

    # Exact total Option C duration: 201 + 149 + 201 + 149 + 201 = 901 frames @ 60fps = 15.02s
    sfx_wav = WORK_DIR / "sfx_dragon_15s.wav"
    music_wav = WORK_DIR / "sfx_music_15s.wav"
    generate_audioldm_15s(15.2, sfx_wav, music_wav)

    with zipfile.ZipFile(BUNDLE_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in (ba_mp4, bb_mp4, sfx_wav, music_wav):
            zf.write(p, p.name)
            print(f"Packed {p.name}: {p.stat().st_size / 1024**2:.2f} MB")

    print(
        f"OPTION C BUNDLE READY: {BUNDLE_ZIP} ({BUNDLE_ZIP.stat().st_size / 1024**2:.2f} MB)"
    )


if __name__ == "__main__":
    main()

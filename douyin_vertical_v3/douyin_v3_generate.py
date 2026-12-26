"""Colab A100 single-pass 81-frame Wan2.2-I2V-A14B high-speed vertical dragon-to-castle generator."""

import gc
import inspect
from pathlib import Path

import imageio
import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from PIL import Image, ImageDraw

MODEL_ID = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
WORK_DIR = Path("/content/douyin_v3")
TARGET_W, TARGET_H = 720, 1280

DEFAULT_NEG_PROMPT = (
    "slow motion, slow-mo, floating, hovering, gliding without flapping, stiff wings, motionless wings, "
    "sluggish, lingering, static, frozen, scene cut, jump cut, hard transition, crossfade, dissolve, "
    "castle disappearing, castle melting, morph glitch, blurry, muddy, deformed anatomy, extra wings, "
    "extra heads, extra tails, mutated claws, cartoon, anime, low poly, overexposed, flickering, text, watermark"
)

DEFAULT_FAST_PROMPT = (
    "High-speed exhilarating blockbuster IMAX vertical 9:16 continuous aerial chase shot, brisk fast "
    "real-time action, zero cuts, NO slow motion: opening immediately as the colossal weathered black "
    "obsidian dragon lets out a fierce roar and violently slams its massive backlit translucent "
    "crimson-amber wings downward in rapid, deep, powerful full-stroke wingbeats, lunging and "
    "accelerating swiftly forward through rushing sunlit clouds straight toward the towering medieval "
    "gothic castle and multi-arch stone viaduct bridge visible ahead; the dynamic aerial camera whips "
    "rapidly backward and sweeps smoothly behind the dragon's muscular back at high speed, chasing "
    "tightly as the dragon beats its enormous wings rapidly and forcefully over and over, diving and "
    "banking swiftly past the glowing gothic castle spires and stone arches before surging steeply "
    "upward into the blazing golden sunrise sky high above the castle, clouds and mist streaking swiftly "
    "past at ferocious airspeed, photorealistic House of the Dragon Weta Digital feature film VFX."
)


def to_uint8_frame(frame) -> np.ndarray:
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        scale = 255.0 if float(arr.max()) <= 1.05 else 1.0
        arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(arr)


def load_wan22_14b_pipe():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    props = torch.cuda.get_device_properties(0)
    print(f"[GPU] {props.name} | VRAM: {props.total_memory / 1024**3:.1f} GB")
    print(f"[LOAD] Loading {MODEL_ID} (float32 VAE + bfloat16 MoE + CPU offload)...")
    vae = AutoencoderKLWan.from_pretrained(
        MODEL_ID, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanImageToVideoPipeline.from_pretrained(
        MODEL_ID, vae=vae, torch_dtype=torch.bfloat16
    )
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    sig = inspect.signature(pipe.__call__)
    print(
        f"[LOAD] Ready! supports guidance_scale_2={'guidance_scale_2' in sig.parameters}"
    )
    return pipe


def make_contact_sheet(
    frames: list[np.ndarray], out_path: Path, cols: int = 3, tile_w: int = 320
):
    n = len(frames)
    indices = np.linspace(0, n - 1, 9, dtype=int).tolist()
    src_h, src_w = frames[0].shape[:2]
    tile_h = round(tile_w * src_h / src_w)
    rows = (len(indices) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (14, 14, 18))
    draw = ImageDraw.Draw(canvas)

    for pos, idx in enumerate(indices):
        r, c = divmod(pos, cols)
        x0, y0 = c * tile_w, r * tile_h
        tile = Image.fromarray(frames[idx]).resize(
            (tile_w, tile_h), Image.Resampling.LANCZOS
        )
        canvas.paste(tile, (x0, y0))
        tag = f"f{idx:02d}/{n - 1} ({idx / max(n - 1, 1) * 4.8:.2f}s)"
        draw.rectangle([x0 + 8, y0 + 8, x0 + 210, y0 + 34], fill=(0, 0, 0))
        draw.text((x0 + 14, y0 + 14), tag, fill=(255, 225, 120))

    canvas.save(out_path, quality=92)
    print(f"[QA] Saved contact sheet: {out_path}")


def run_single_pass_fast(
    pipe,
    init_img_path: Path,
    prompt: str = DEFAULT_FAST_PROMPT,
    negative_prompt: str = DEFAULT_NEG_PROMPT,
    num_frames: int = 81,
    fallback_frames: int = 69,
    steps: int = 32,
    seed: int = 3401,
    guidance_scale: float = 3.5,
    guidance_scale_2: float = 3.5,
) -> dict:
    """Run single unbroken 81-frame 14B high-speed flight (with automatic OOM fallback to 69f)."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    mod = int(pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1])
    w = (TARGET_W // mod) * mod
    h = (TARGET_H // mod) * mod
    pil = (
        Image.open(init_img_path)
        .convert("RGB")
        .resize((w, h), Image.Resampling.LANCZOS)
    )
    has_g2 = "guidance_scale_2" in inspect.signature(pipe.__call__).parameters

    def _invoke(n_fr: int):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        kwargs = {
            "image": pil,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "height": h,
            "width": w,
            "num_frames": n_fr,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "generator": gen,
        }
        if has_g2:
            kwargs["guidance_scale_2"] = guidance_scale_2
        print(
            f"[GEN] {w}x{h} | {n_fr}f | {steps} steps | seed={seed} | cfg=({guidance_scale}, {guidance_scale_2})"
        )
        return pipe(**kwargs).frames[0]

    try:
        raw = _invoke(num_frames)
    except torch.cuda.OutOfMemoryError:
        print(
            f"[WARN] OOM at {num_frames}f on this GPU; clearing cache & retrying at {fallback_frames}f..."
        )
        torch.cuda.empty_cache()
        gc.collect()
        raw = _invoke(fallback_frames)

    frames = [to_uint8_frame(fr) for fr in raw]
    torch.cuda.empty_cache()
    gc.collect()

    npy_path = WORK_DIR / "fast_raw_frames.npy"
    np.save(npy_path, np.stack(frames, axis=0))

    preview_mp4 = WORK_DIR / "fast_preview_18fps.mp4"
    imageio.mimwrite(
        str(preview_mp4),
        frames,
        fps=18,
        codec="libx264",
        quality=None,
        output_params=["-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"],
        macro_block_size=16,
    )

    contact_path = WORK_DIR / "fast_contact.jpg"
    make_contact_sheet(frames, contact_path, cols=3, tile_w=320)

    diffs = [
        float(
            np.mean(
                np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))
            )
        )
        for i in range(1, len(frames))
    ]
    print(
        f"[FAST PASS DONE] {len(frames)}f | MAE med={np.median(diffs):.2f}, "
        f"min={min(diffs):.2f}, max={max(diffs):.2f}"
    )
    return {
        "num_frames": len(frames),
        "npy_path": npy_path,
        "contact_path": contact_path,
        "preview_mp4": preview_mp4,
    }

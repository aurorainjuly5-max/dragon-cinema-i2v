"""Colab A100 core runner for Wan2.2-I2V-A14B 9:16 vertical two-stage dynamic relay."""

import gc
import inspect
from pathlib import Path

import imageio
import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from PIL import Image, ImageDraw

MODEL_ID = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
WORK_DIR = Path("/content/douyin_v2")
TARGET_W, TARGET_H = 720, 1280

DEFAULT_NEG_PROMPT = (
    "static, frozen, stiff wings, motionless wings, gliding without flapping, slow motion freeze, "
    "scene cut, jump cut, hard transition, crossfade, dissolve, sudden warp, morph glitch, "
    "blurry, muddy, deformed anatomy, extra wings, extra heads, extra tails, mutated claws, "
    "cartoon, anime, low poly, plastic, overexposed, flickering, text, watermark, subtitles, border"
)

DEFAULT_PASS1_PROMPT = (
    "Dynamic blockbuster IMAX vertical 9:16 continuous aerial shot, zero cuts: opening immediately "
    "from the colossal obsidian dragon's blazing molten-gold slit eye narrowing sharply with fierce "
    "energy as mist and sunrise clouds whip past its jaws, the camera rapidly swoops and pulls "
    "backward in one fluid high-speed unbroken movement; the dragon unleashes a thunderous roar, "
    "twists its armored neck powerfully, and violently drives its massive backlit translucent "
    "crimson-amber wings in deep full-stroke powerful downbeats, bursting forward out of sunlit "
    "golden cloud banks high above snow-capped alpine peaks, billowing cloud wake swirling behind "
    "its beating wings, relentless kinetic energy, photorealistic House of the Dragon VFX."
)

DEFAULT_PASS2_PROMPT = (
    "Unbroken continuous high-speed aerial chase shot seamlessly carrying forward the colossal "
    "black-and-crimson dragon's powerful flight momentum, zero cuts: the dragon continuously and "
    "vigorously flaps its huge translucent crimson-amber wings up and down in deep athletic "
    "full-stroke wingbeats, surging powerfully upward and banking smoothly forward as the camera "
    "gracefully orbits around its flank to a dramatic rear three-quarter hero angle; ahead, the "
    "rolling sunlit golden cloud sea parts dramatically to reveal a grand majestic medieval gothic "
    "fantasy castle with tall dark spires, warm glowing windows, and a monumental arched stone "
    "viaduct bridge crowned by blazing golden sunrise god rays; the dragon climbs triumphantly "
    "high toward and over the castle spires, dynamic clouds rushing below, photorealistic IMAX VFX."
)


def to_uint8_frame(frame) -> np.ndarray:
    """Convert PIL or float/uint8 ndarray frame to contiguous HxWx3 uint8."""
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        scale = 255.0 if float(arr.max()) <= 1.05 else 1.0
        arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(arr)


def load_wan22_14b_pipe():
    """Load Wan2.2-I2V-A14B dual-expert MoE pipeline safely for A100 80GB."""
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


def _align_dims(pipe, width: int, height: int) -> tuple[int, int]:
    mod = int(pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1])
    w = (width // mod) * mod
    h = (height // mod) * mod
    return w, h


def _generate_clip(
    pipe,
    init_img: Image.Image,
    prompt: str,
    negative_prompt: str,
    num_frames: int,
    steps: int,
    seed: int,
    guidance_scale: float = 3.5,
    guidance_scale_2: float = 3.5,
) -> list[np.ndarray]:
    w, h = _align_dims(pipe, TARGET_W, TARGET_H)
    pil = init_img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    kwargs = {
        "image": pil,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "height": h,
        "width": w,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "generator": gen,
    }
    if "guidance_scale_2" in inspect.signature(pipe.__call__).parameters:
        kwargs["guidance_scale_2"] = guidance_scale_2

    print(
        f"[GEN] {w}x{h} | {num_frames}f | {steps} steps | seed={seed} | cfg=({guidance_scale}, {guidance_scale_2})"
    )
    raw = pipe(**kwargs).frames[0]
    frames = [to_uint8_frame(fr) for fr in raw]
    torch.cuda.empty_cache()
    gc.collect()
    return frames


def _laplacian_sharpness(rgb: np.ndarray) -> float:
    """Fast pure-NumPy Laplacian variance sharpness metric on downsampled luma."""
    gray = (
        0.299 * rgb[::2, ::2, 0] + 0.587 * rgb[::2, ::2, 1] + 0.114 * rgb[::2, ::2, 2]
    ).astype(np.float32)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def select_dynamic_relay_frame(
    frames: list[np.ndarray], win_start: int | None = None, win_end: int | None = None
) -> tuple[int, list[dict]]:
    """Select an energetic, crisp mid-motion relay frame in Pass 1's active tail window."""
    n = len(frames)
    lo = win_start if win_start is not None else max(int(n * 0.68), 1)
    hi = win_end if win_end is not None else min(n - 6, int(n * 0.90))
    if hi <= lo:
        lo, hi = max(1, n - 12), n - 2

    records = []
    for idx in range(lo, hi + 1):
        prev_f = frames[idx - 1].astype(np.float32)
        cur_f = frames[idx].astype(np.float32)
        next_f = frames[idx + 1].astype(np.float32)
        motion = 0.5 * (
            float(np.mean(np.abs(cur_f - prev_f)))
            + float(np.mean(np.abs(next_f - cur_f)))
        )
        sharp = _laplacian_sharpness(frames[idx])
        records.append({"idx": idx, "motion": motion, "sharp": sharp})

    max_m = max(r["motion"] for r in records) + 1e-6
    max_s = max(r["sharp"] for r in records) + 1e-6
    best_idx = records[0]["idx"]
    best_score = -1.0
    for r in records:
        # Favor brisk active motion + high sharpness, with tiny preference for later progress
        prog = (r["idx"] - lo) / max(hi - lo, 1)
        score = 0.50 * (r["motion"] / max_m) + 0.42 * (r["sharp"] / max_s) + 0.08 * prog
        r["score"] = round(score, 4)
        if score > best_score:
            best_score = score
            best_idx = r["idx"]
    return best_idx, records


def make_contact_sheet(
    frames: list[np.ndarray],
    indices: list[int],
    out_path: Path,
    cols: int = 3,
    tile_w: int = 360,
    highlight_idx: int | None = None,
    labels: list[str] | None = None,
):
    """Save a labeled multi-tile visual QA contact sheet."""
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
        tag = labels[pos] if labels else f"f{idx:02d} ({idx / 15.0:.2f}s)"
        if highlight_idx is not None and idx == highlight_idx:
            draw.rectangle(
                [x0 + 3, y0 + 3, x0 + tile_w - 4, y0 + tile_h - 4],
                outline=(40, 255, 110),
                width=6,
            )
            tag += " [RELAY]"
        draw.rectangle([x0 + 8, y0 + 8, x0 + 215, y0 + 34], fill=(0, 0, 0))
        draw.text((x0 + 14, y0 + 14), tag, fill=(255, 225, 120))

    canvas.save(out_path, quality=92)
    print(f"[QA] Saved contact sheet: {out_path}")


def run_pass1(
    pipe,
    init_img_path: Path,
    prompt: str = DEFAULT_PASS1_PROMPT,
    negative_prompt: str = DEFAULT_NEG_PROMPT,
    num_frames: int = 65,
    steps: int = 40,
    seed: int = 1401,
    guidance_scale: float = 3.5,
    guidance_scale_2: float = 3.5,
    manual_relay_idx: int | None = None,
) -> dict:
    """Execute Pass 1, pick dynamic relay frame, save frames + preview + QA sheet."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    frames = _generate_clip(
        pipe,
        Image.open(init_img_path),
        prompt,
        negative_prompt,
        num_frames,
        steps,
        seed,
        guidance_scale,
        guidance_scale_2,
    )
    auto_idx, records = select_dynamic_relay_frame(frames)
    relay_idx = manual_relay_idx if manual_relay_idx is not None else auto_idx

    np.save(WORK_DIR / "pass1_frames.npy", np.stack(frames, axis=0))
    relay_path = WORK_DIR / "relay_frame.png"
    Image.fromarray(frames[relay_idx]).save(relay_path)

    preview_mp4 = WORK_DIR / "pass1_preview_15fps.mp4"
    imageio.mimwrite(
        str(preview_mp4),
        frames,
        fps=15,
        codec="libx264",
        quality=None,
        output_params=["-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"],
        macro_block_size=16,
    )

    sample_ids = sorted(
        set(np.linspace(0, len(frames) - 1, 8, dtype=int).tolist() + [relay_idx])
    )[:9]
    contact_path = WORK_DIR / "pass1_contact.jpg"
    make_contact_sheet(
        frames, sample_ids, contact_path, cols=3, tile_w=320, highlight_idx=relay_idx
    )

    diffs = [
        float(
            np.mean(
                np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))
            )
        )
        for i in range(1, len(frames))
    ]
    print(
        f"[PASS1 DONE] {len(frames)}f | relay_idx={relay_idx} ({relay_idx / 15.0:.2f}s) | "
        f"MAE med={np.median(diffs):.2f}, min={min(diffs):.2f}, max={max(diffs):.2f}"
    )
    return {
        "relay_idx": relay_idx,
        "relay_path": relay_path,
        "contact_path": contact_path,
        "preview_mp4": preview_mp4,
        "records": records,
    }


def run_pass2(
    pipe,
    relay_idx: int,
    prompt: str = DEFAULT_PASS2_PROMPT,
    negative_prompt: str = DEFAULT_NEG_PROMPT,
    num_frames: int = 73,
    steps: int = 40,
    seed: int = 2401,
    guidance_scale: float = 3.5,
    guidance_scale_2: float = 3.5,
) -> dict:
    """Execute Pass 2 seamlessly from relay_frame.png, save frames + seam QA sheet."""
    relay_path = WORK_DIR / "relay_frame.png"
    pass1 = np.load(WORK_DIR / "pass1_frames.npy")
    frames = _generate_clip(
        pipe,
        Image.open(relay_path),
        prompt,
        negative_prompt,
        num_frames,
        steps,
        seed,
        guidance_scale,
        guidance_scale_2,
    )
    np.save(WORK_DIR / "pass2_frames.npy", np.stack(frames, axis=0))

    preview_mp4 = WORK_DIR / "pass2_preview_15fps.mp4"
    imageio.mimwrite(
        str(preview_mp4),
        frames,
        fps=15,
        codec="libx264",
        quality=None,
        output_params=["-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"],
        macro_block_size=16,
    )

    sample_ids = np.linspace(0, len(frames) - 1, 9, dtype=int).tolist()
    contact_path = WORK_DIR / "pass2_contact.jpg"
    make_contact_sheet(frames, sample_ids, contact_path, cols=3, tile_w=320)

    # Seam verification strip: 3 frames before relay + relay + 2 frames into Pass 2
    seam_frames = [
        pass1[max(0, relay_idx - 2)],
        pass1[max(0, relay_idx - 1)],
        frames[0],
        frames[1],
        frames[2],
        frames[3],
    ]
    seam_labels = ["P1[-2]", "P1[-1]", "RELAY(P2[0])", "P2[1]", "P2[2]", "P2[3]"]
    seam_path = WORK_DIR / "relay_seam_strip.jpg"
    make_contact_sheet(
        seam_frames,
        list(range(6)),
        seam_path,
        cols=3,
        tile_w=300,
        highlight_idx=2,
        labels=seam_labels,
    )

    diffs = [
        float(
            np.mean(
                np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))
            )
        )
        for i in range(1, len(frames))
    ]
    seam_mae = float(
        np.mean(
            np.abs(pass1[relay_idx].astype(np.float32) - frames[0].astype(np.float32))
        )
    )
    print(
        f"[PASS2 DONE] {len(frames)}f | seam_MAE(P1[relay] vs P2[0])={seam_mae:.2f} | "
        f"MAE med={np.median(diffs):.2f}, min={min(diffs):.2f}, max={max(diffs):.2f}"
    )
    return {
        "contact_path": contact_path,
        "seam_path": seam_path,
        "preview_mp4": preview_mp4,
        "seam_mae": seam_mae,
    }

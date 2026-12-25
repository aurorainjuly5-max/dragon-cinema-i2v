"""Bridge the exact 3 Wan2.2 clips seamlessly with Wan2.1-FLF2V-14B and add AudioLDM SFX."""

import subprocess
from pathlib import Path

import imageio
import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from PIL import Image
from scipy.io import wavfile
from transformers import CLIPVisionModel

OUT_DIR = Path("/content/flf2v_bridge")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_all_frames(mp4_path: Path) -> tuple[list[np.ndarray], float]:
    reader = imageio.get_reader(str(mp4_path))
    meta = reader.get_meta_data()
    fps = float(meta.get("fps", 24.0))
    frames = [np.asarray(fr, dtype=np.uint8) for fr in reader]
    reader.close()
    print(
        f"Loaded {mp4_path.name}: {len(frames)} frames, {frames[0].shape[1]}x{frames[0].shape[0]} @ {fps:.1f}fps"
    )
    return frames, fps


def to_uint8_frame(frame) -> np.ndarray:
    if isinstance(frame, Image.Image):
        return np.array(frame.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return arr


def generate_bridges(
    c1_last: np.ndarray,
    c2_first: np.ndarray,
    c2_last: np.ndarray,
    c3_first: np.ndarray,
    target_w: int,
    target_h: int,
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
        "scene cut, jump cut, hard transition, crossfade, dissolve, static, blurry, "
        "distorted anatomy, extra wings, extra heads, deformed claws, cartoon, flickering, text, watermark"
    )
    # 720p native dimensions for FLF2V-14B-720P
    flf_w, flf_h = 1280, 720

    def run_bridge(
        model_pipe,
        tag: str,
        img_a: np.ndarray,
        img_b: np.ndarray,
        prompt: str,
        seed: int,
    ) -> list[np.ndarray]:
        print(f"=== Generating {tag} ({flf_w}x{flf_h}, 33 frames) ===")
        pil_a = (
            Image.fromarray(img_a)
            .convert("RGB")
            .resize((flf_w, flf_h), Image.Resampling.LANCZOS)
        )
        pil_b = (
            Image.fromarray(img_b)
            .convert("RGB")
            .resize((flf_w, flf_h), Image.Resampling.LANCZOS)
        )
        gen = torch.Generator(device="cpu").manual_seed(seed)
        out = model_pipe(
            image=pil_a,
            last_image=pil_b,
            prompt=prompt,
            negative_prompt=neg,
            height=flf_h,
            width=flf_w,
            num_frames=33,
            num_inference_steps=32,
            guidance_scale=5.0,
            generator=gen,
        ).frames[0]
        frames = [
            np.array(
                Image.fromarray(to_uint8_frame(fr)).resize(
                    (target_w, target_h), Image.Resampling.LANCZOS
                ),
                dtype=np.uint8,
            )
            for fr in out
        ]
        torch.cuda.empty_cache()
        print(f"Finished {tag}: {len(frames)} frames")
        return frames

    prompt_a = (
        "Smooth continuous unbroken aerial camera pullback through golden sunlit clouds, "
        "seamlessly transitioning from the roaring dark dragon head into the full colossal obsidian dragon "
        "soaring with huge outstretched amber-veined wings above a rolling golden cloud sea and snow peaks, "
        "same dragon, same golden hour lighting, fluid natural motion, no cuts."
    )
    prompt_b = (
        "Smooth continuous unbroken aerial camera orbit sweeping gracefully around behind the colossal "
        "soaring obsidian dragon with glowing crimson-amber wings above golden sunrise clouds, "
        "smoothly revealing the grand medieval gothic fantasy castle with tall dark spires, glowing windows, "
        "and long arched stone bridge straight ahead, fluid natural flight, no cuts."
    )

    bridge_a = run_bridge(
        pipe, "Bridge A (clip1 -> clip2)", c1_last, c2_first, prompt_a, seed=301
    )
    bridge_b = run_bridge(
        pipe, "Bridge B (clip2 -> clip3)", c2_last, c3_first, prompt_b, seed=302
    )

    del pipe, vae, image_encoder
    torch.cuda.empty_cache()
    return bridge_a, bridge_b


def generate_audioldm_tracks(duration: float, out_sfx: Path, out_music: Path):
    from diffusers import AudioLDMPipeline

    print(f"Generating AudioLDM SFX & orchestral score ({duration:.2f}s) ...")
    pipe = AudioLDMPipeline.from_pretrained(
        "cvssp/audioldm-s-full-v2", torch_dtype=torch.float16
    )
    pipe = pipe.to("cuda")

    sfx = pipe(
        "Colossal dragon roaring fiercely, heavy giant leather wing flaps whooshing powerfully, rushing high altitude wind, cinematic movie sound effect",
        negative_prompt="low quality, speech, talking, vocals, static glitch",
        audio_length_in_s=duration,
        num_inference_steps=80,
        generator=torch.Generator("cuda").manual_seed(77),
    ).audios[0]
    wavfile.write(str(out_sfx), rate=16000, data=np.clip(sfx, -1.0, 1.0))

    music = pipe(
        "Epic fantasy orchestral trailer music, majestic deep brass horns and sweeping strings crescendo, soaring sunrise climax",
        negative_prompt="low quality, pop beat, vocals, singing, speech",
        audio_length_in_s=duration,
        num_inference_steps=80,
        generator=torch.Generator("cuda").manual_seed(88),
    ).audios[0]
    wavfile.write(str(out_music), rate=16000, data=np.clip(music, -1.0, 1.0))

    del pipe
    torch.cuda.empty_cache()


def main():
    c1, fps = read_all_frames(Path("/content/clip1_eye.mp4"))
    c2, _ = read_all_frames(Path("/content/clip2_clouds.mp4"))
    c3, _ = read_all_frames(Path("/content/clip3_castle.mp4"))
    h, w = c1[0].shape[:2]

    bridge_a, bridge_b = generate_bridges(c1[-1], c2[0], c2[-1], c3[0], w, h)

    # Drop boundary duplicate frames so playback is 100% seamless frame-to-frame
    all_frames = c1 + bridge_a[1:-1] + c2 + bridge_b[1:-1] + c3
    silent_mp4 = OUT_DIR / "dragon_exact_seamless_silent.mp4"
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
        f"Seamless silent video saved: {silent_mp4} ({len(all_frames)} frames, {duration:.2f}s)"
    )

    sfx_wav = OUT_DIR / "sfx_dragon.wav"
    music_wav = OUT_DIR / "sfx_music.wav"
    generate_audioldm_tracks(duration, sfx_wav, music_wav)

    final_mp4 = Path("/content/dragon_exact_seamless_sfx_final.mp4")
    fade_out_start = max(0.0, duration - 0.85)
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
            (
                f"[1:a]volume=1.15[a1];[2:a]volume=0.52[a2];"
                f"[a1][a2]amix=inputs=2:duration=first:dropout_transition=2,"
                f"afade=t=in:st=0:d=0.3,afade=t=out:st={fade_out_start:.2f}:d=0.8,"
                f"alimiter=limit=0.95[aout]"
            ),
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
    print(
        f"FINAL EXACT SEAMLESS + SFX MP4 READY: {final_mp4} ({final_mp4.stat().st_size / 1024**2:.2f} MB)"
    )


if __name__ == "__main__":
    main()

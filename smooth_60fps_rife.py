"""Interpolate dragon_exact_seamless_sfx_final.mp4 to liquid-smooth 60fps via RIFE v4.26 (with FFmpeg optical-flow fallback)."""

import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

SRC_MP4 = Path("/content/dragon_exact_seamless_sfx_final.mp4")
WORK_DIR = Path("/content/rife_smooth")
WORK_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = Path("/content/dragon_exact_seamless_60fps_final.mp4")


def _try_practical_rife() -> Path | None:
    """Run Practical-RIFE v4.26 on GPU to generate 96fps (4x) then return its silent MP4."""
    rife_dir = WORK_DIR / "Practical-RIFE"
    train_log = rife_dir / "train_log"
    if not rife_dir.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/hzwer/Practical-RIFE.git",
                str(rife_dir),
            ],
            check=True,
        )
    train_log.mkdir(parents=True, exist_ok=True)

    # Download RIFE v4.26 weights directly from HuggingFace (bypasses Google Drive quotas)
    weights_ok = (train_log / "flownet.pkl").exists()
    if not weights_ok:
        zip_path = WORK_DIR / "RIFE_v4.26.zip"
        try:
            url = (
                "https://huggingface.co/Bash2X/RIFE-Models/resolve/main/RIFE_v4.26.zip"
            )
            print(f"Downloading RIFE v4.26 weights: {url}")
            urllib.request.urlretrieve(url, str(zip_path))
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(str(WORK_DIR / "rife_extracted"))
            for pkl in (WORK_DIR / "rife_extracted").rglob("*.pkl"):
                shutil.copy2(pkl, train_log / pkl.name)
            for pyf in (WORK_DIR / "rife_extracted").rglob("*.py"):
                shutil.copy2(pyf, train_log / pyf.name)
            weights_ok = (train_log / "flownet.pkl").exists()
        except (OSError, zipfile.BadZipFile) as exc:
            print(f"RIFE v4.26 zip download failed: {exc}")

    if not weights_ok:
        url2 = "https://huggingface.co/daydreamlive/RIFE/resolve/main/train_log/flownet.pkl"
        print(f"Trying mirror: {url2}")
        urllib.request.urlretrieve(url2, str(train_log / "flownet.pkl"))

    # Use 2x (48fps) then 4x (96fps) via --multi=4? Better: run --multi=2 for 48fps or --exp=2 for 96fps
    rife_out = WORK_DIR / "rife_96fps.mp4"
    print(
        "Running Practical-RIFE 4x AI optical-flow interpolation (24fps -> 96fps) on A100..."
    )
    subprocess.run(
        [
            "python3",
            str(rife_dir / "inference_video.py"),
            "--exp=2",
            f"--video={SRC_MP4}",
            f"--output={rife_out}",
        ],
        cwd=str(rife_dir),
        check=True,
    )
    if rife_out.exists() and rife_out.stat().st_size > 100_000:
        print(
            f"RIFE 96fps done: {rife_out} ({rife_out.stat().st_size / 1024**2:.2f} MB)"
        )
        return rife_out
    return None


def main():
    assert SRC_MP4.exists(), f"Missing source video: {SRC_MP4}"
    print(f"Source video: {SRC_MP4} ({SRC_MP4.stat().st_size / 1024**2:.2f} MB)")

    rife_video = None
    try:
        rife_video = _try_practical_rife()
    except (subprocess.CalledProcessError, OSError, RuntimeError) as exc:
        print(
            f"Practical-RIFE failed ({exc}); falling back to FFmpeg optical-flow minterpolate."
        )

    if rife_video is not None:
        # Resample 96fps RIFE output to silky-smooth CFR 60fps while copying crisp original AAC audio
        print("Encoding final 60fps H.264 (CRF 16) + original AudioLDM AAC audio...")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(rife_video),
                "-i",
                str(SRC_MP4),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-r",
                "60",
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                "-shortest",
                str(OUT_MP4),
            ],
            check=True,
        )
        engine = "RIFE v4.26 (4x AI optical-flow -> 60fps)"
    else:
        print("Running FFmpeg motion-compensated optical-flow minterpolate -> 60fps...")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(SRC_MP4),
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
                str(OUT_MP4),
            ],
            check=True,
        )
        engine = "FFmpeg minterpolate (optical-flow -> 60fps)"

    print(f"ENGINE USED: {engine}")
    print(
        f"FINAL 60FPS SILKY-SMOOTH MP4 READY: {OUT_MP4} ({OUT_MP4.stat().st_size / 1024**2:.2f} MB)"
    )


if __name__ == "__main__":
    main()

import os
import json
import time
import argparse
import requests
from datasets import load_dataset

BASE_IMG_DIR = "ai_samples/images"
BASE_VID_DIR = "ai_samples/videos"
MANIFEST_PATH = "ai_samples/manifest.jsonl"

os.makedirs(BASE_IMG_DIR, exist_ok=True)
os.makedirs(BASE_VID_DIR, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AI-Forensics-Research/1.0"}

def log_manifest(entry):
    with open(MANIFEST_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

def save_pil_image(pil_img, dest_path):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    pil_img.save(dest_path, format="JPEG", quality=95)

def download_stream_file(url, dest_path, timeout=45):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        if os.path.getsize(dest_path) < 4096:
            os.remove(dest_path)
            return False
        return True
    except Exception:
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return False

def fetch_midjourney_hf(count=5):
    """Streams Midjourney V5/V6 samples from Hugging Face (ehristoforu/midjourney-images)."""
    print(f"--- Fetching {count} Midjourney images from Hugging Face ---")
    saved = 0
    try:
        ds = load_dataset("ehristoforu/midjourney-images", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if saved >= count:
                break
            img = row.get("image")
            if img is None:
                continue
            dest = os.path.join(BASE_IMG_DIR, "midjourney", f"mj_{idx:04d}.jpg")
            if not os.path.exists(dest):
                save_pil_image(img, dest)
                saved += 1
                print(f"  [+] Midjourney ({saved}/{count}): {dest}")
                log_manifest({"file": dest, "generator": "midjourney", "type": "image", "source": "hf:ehristoforu/midjourney-images"})
    except Exception as e:
        print(f"  [!] Midjourney HF stream error: {e}")
    return saved

def fetch_sd_and_dalle_hf(count=5):
    """Streams Stable Diffusion XL & DALL-E 3 samples from Hugging Face (lrzpellegrini/AI-GenBench-fake_part)."""
    print(f"\n--- Fetching {count} Stable Diffusion / GenBench images from Hugging Face ---")
    saved = 0
    try:
        ds = load_dataset("lrzpellegrini/AI-GenBench-fake_part", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if saved >= count:
                break
            img = row.get("image")
            gen_raw = str(row.get("generator", row.get("model", "stable_diffusion"))).lower()
            tag = "sdxl" if "stable" in gen_raw else ("dalle3" if "dalle" in gen_raw else "genbench_ai")
            if img is None:
                continue
            dest = os.path.join(BASE_IMG_DIR, tag, f"{tag}_{idx:04d}.jpg")
            if not os.path.exists(dest):
                save_pil_image(img, dest)
                saved += 1
                print(f"  [+] {tag.upper()} ({saved}/{count}): {dest}")
                log_manifest({"file": dest, "generator": tag, "type": "image", "source": "hf:lrzpellegrini/AI-GenBench-fake_part"})
    except Exception as e:
        print(f"  [!] GenBench HF stream error: {e}")
    return saved

def fetch_flux_civitai(count=5):
    """Queries Civitai public API specifically for Flux.1 / Flux.2 & SDXL images."""
    print(f"\n--- Fetching {count} Flux / Stable Diffusion images from Civitai API ---")
    saved = 0
    url = "https://civitai.com/api/v1/images?limit=100&nsfw=None&sort=Most%20Reactions"
    pages = 0
    while saved < count and url and pages < 8:
        pages += 1
        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as e:
            print(f"  [!] Civitai API error: {e}")
            break

        for item in payload.get("items", []):
            if item.get("thumbnail") is not None:
                continue  # skip videos here
            meta = item.get("meta") or {}
            model_name = str(meta.get("Model", "")).lower()
            # Filter for Flux or SD models
            if "flux" in model_name:
                gen_folder = "flux"
            elif any(k in model_name for k in ["sdxl", "pony", "illustrious", "stable", "sd"]):
                gen_folder = "stable_diffusion"
            else:
                continue

            media_url = item.get("url", "")
            item_id = item.get("id")
            dest = os.path.join(BASE_IMG_DIR, gen_folder, f"civitai_{gen_folder}_{item_id}.jpg")
            if not os.path.exists(dest) and download_stream_file(media_url, dest):
                saved += 1
                print(f"  [+] {gen_folder.upper()} ({saved}/{count}): {dest} (Model: {meta.get('Model')})")
                log_manifest({
                    "file": dest, "generator": gen_folder, "model_detail": meta.get("Model"),
                    "type": "image", "source": "civitai", "url": media_url
                })
                if saved >= count:
                    break
        url = payload.get("metadata", {}).get("nextPage")
        time.sleep(0.4)
    return saved

def fetch_hf_video_benchmarks(per_model=3):
    """Fetches benchmark AI videos (Sora, Runway, Kling, Veo) from public Hugging Face repositories."""
    print(f"\n--- Fetching AI Videos (Sora, Runway, Kling, Veo) from Hugging Face ---")
    repos = [
        ("sora", "Rapidata/text-2-video-human-preferences-sora-2-pro"),
        ("runway", "Rapidata/text-2-video-human-preferences-runway-alpha"),
        ("kling", "Rapidata/text-2-video-human-preferences-kling-1-5"),
        ("veo_firefly", "contralabs/video-detail-annotation"),
    ]
    total_saved = 0

    for tag, repo_id in repos:
        saved_repo = 0
        try:
            ds = load_dataset(repo_id, split="train", streaming=True)
            for idx, row in enumerate(ds):
                if saved_repo >= per_model:
                    break
                # Inspect columns for video URL, bytes, or VideoDecoder object
                vid_obj = row.get("video") or row.get("video_url") or row.get("url")
                dest = os.path.join(BASE_VID_DIR, tag, f"{tag}_{idx:04d}.mp4")
                if os.path.exists(dest):
                    continue

                if isinstance(vid_obj, str) and vid_obj.startswith("http"):
                    if download_stream_file(vid_obj, dest):
                        saved_repo += 1
                        total_saved += 1
                        print(f"  [+] {tag.upper()} Video ({saved_repo}/{per_model}): {dest}")
                        log_manifest({"file": dest, "generator": tag, "type": "video", "source": f"hf:{repo_id}"})
                elif isinstance(vid_obj, dict) and "bytes" in vid_obj and vid_obj["bytes"]:
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with open(dest, "wb") as vf:
                        vf.write(vid_obj["bytes"])
                    saved_repo += 1
                    total_saved += 1
                    print(f"  [+] {tag.upper()} Video ({saved_repo}/{per_model}): {dest}")
                    log_manifest({"file": dest, "generator": tag, "type": "video", "source": f"hf:{repo_id}"})
        except Exception as e:
            print(f"  [!] Skipping {repo_id} ({e})")

    return total_saved

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch labeled AI images & videos across multiple generators.")
    parser.add_argument("--per-image-gen", type=int, default=5, help="Images per generator family")
    parser.add_argument("--per-video-gen", type=int, default=3, help="Videos per generator family")
    args = parser.parse_args()

    mj = fetch_midjourney_hf(count=args.per_image_gen)
    sd = fetch_sd_and_dalle_hf(count=args.per_image_gen)
    fl = fetch_flux_civitai(count=args.per_image_gen)
    vd = fetch_hf_video_benchmarks(per_model=args.per_video_gen)

    print(f"\nCompleted! Downloaded {mj + sd + fl} images and {vd} videos into ./ai_samples/")

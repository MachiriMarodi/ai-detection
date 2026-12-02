import os
import json
import time
import argparse
import requests

IMG_DIR = "ai_samples/images"
VID_DIR = "ai_samples/videos"
MANIFEST_PATH = "ai_samples/manifest.jsonl"

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(VID_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AI-Detection-Research/1.0"
}

def log_manifest(entry):
    with open(MANIFEST_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

def download_binary(url, dest_path, timeout=45):
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            content_type = r.headers.get("Content-Type", "").lower()
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
        if os.path.getsize(dest_path) < 4096:
            os.remove(dest_path)
            return False, content_type
        return True, content_type
    except Exception as e:
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return False, str(e)

def fetch_from_civitai(target_images=10, target_videos=5):
    """Fetches SFW AI-generated images and videos from Civitai's public /api/v1/images endpoint."""
    print(f"--- Fetching up to {target_images} AI images & {target_videos} AI videos from Civitai ---")
    url = "https://civitai.com/api/v1/images?limit=100&nsfw=None&sort=Most%20Reactions"
    img_count = 0
    vid_count = 0
    pages_checked = 0

    while (img_count < target_images or vid_count < target_videos) and url and pages_checked < 6:
        pages_checked += 1
        try:
            resp = requests.get(url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as e:
            print(f"  [!] Civitai API request failed: {e}")
            break

        for item in payload.get("items", []):
            media_url = item.get("url", "")
            item_id = item.get("id")
            meta = item.get("meta") or {}
            # In Civitai API v1, videos have a non-null 'thumbnail' dict or .mp4/.webm extension
            is_video = (item.get("thumbnail") is not None) or media_url.lower().endswith((".mp4", ".webm"))

            if is_video and vid_count < target_videos:
                # Request original MP4 stream by replacing width/transcode segment if needed
                dest = os.path.join(VID_DIR, f"civitai_{item_id}.mp4")
                if not os.path.exists(dest):
                    ok, ctype = download_binary(media_url, dest)
                    if ok and "video" in ctype:
                        vid_count += 1
                        print(f"  [+] Video ({vid_count}/{target_videos}): {dest} ({os.path.getsize(dest)/1024:.1f} KB)")
                        log_manifest({
                            "file": dest, "source": "civitai", "type": "video",
                            "url": media_url, "model": meta.get("Model", "unknown")
                        })
                    elif os.path.exists(dest):
                        os.remove(dest)

            elif not is_video and img_count < target_images:
                dest = os.path.join(IMG_DIR, f"civitai_{item_id}.jpg")
                if not os.path.exists(dest):
                    ok, ctype = download_binary(media_url, dest)
                    if ok and "image" in ctype:
                        img_count += 1
                        print(f"  [+] Image ({img_count}/{target_images}): {dest} ({os.path.getsize(dest)/1024:.1f} KB)")
                        log_manifest({
                            "file": dest, "source": "civitai", "type": "image",
                            "url": media_url, "model": meta.get("Model", "unknown")
                        })
                    elif os.path.exists(dest):
                        os.remove(dest)

            if img_count >= target_images and vid_count >= target_videos:
                break

        url = payload.get("metadata", {}).get("nextPage")
        time.sleep(0.5)

    return img_count, vid_count

def fetch_huggingface_ai_videos(max_videos=6):
    """Fetches benchmark AI product videos (Veo 3.1, Firefly, Grok Imagine) from Hugging Face."""
    print(f"\n--- Fetching up to {max_videos} benchmark AI videos from Hugging Face (contralabs/video-detail-annotation) ---")
    api_url = "https://huggingface.co/api/datasets/contralabs/video-detail-annotation/tree/main/videos"
    downloaded = 0
    try:
        resp = requests.get(api_url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        files = resp.json()
    except Exception as e:
        print(f"  [!] Hugging Face API failed: {e}")
        return 0

    for f in files:
        if downloaded >= max_videos:
            break
        path = f.get("path", "")
        if not path.endswith(".mp4"):
            continue
        fname = os.path.basename(path)
        dest = os.path.join(VID_DIR, f"hf_{fname}")
        raw_url = f"https://huggingface.co/datasets/contralabs/video-detail-annotation/resolve/main/{path}"

        if not os.path.exists(dest):
            ok, _ = download_binary(raw_url, dest)
            if ok:
                downloaded += 1
                print(f"  [+] HF Video ({downloaded}/{max_videos}): {dest} ({os.path.getsize(dest)/1024:.1f} KB)")
                log_manifest({
                    "file": dest, "source": "huggingface:contralabs/video-detail-annotation",
                    "type": "video", "url": raw_url
                })
    return downloaded

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Programmatically download AI images and videos for forensic feature extraction.")
    parser.add_argument("--images", type=int, default=12, help="Number of AI images to fetch")
    parser.add_argument("--videos", type=int, default=6, help="Number of AI videos to fetch")
    args = parser.parse_args()

    c_imgs, c_vids = fetch_from_civitai(target_images=args.images, target_videos=max(2, args.videos // 2))
    hf_vids = fetch_huggingface_ai_videos(max_videos=max(2, args.videos - c_vids))

    print(f"\nDone! Stored {c_imgs} images in ./{IMG_DIR}/ and {c_vids + hf_vids} videos in ./{VID_DIR}/")
    print(f"Provenance manifest saved to ./{MANIFEST_PATH}")

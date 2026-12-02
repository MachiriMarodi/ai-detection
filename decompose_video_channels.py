import os
import sys
import shutil
import argparse
import numpy as np
import cv2

def make_channel_tinted_frame(channel_2d, color_idx):
    """
    Maps a single 0-255 channel matrix to a white-to-pure-color BGR frame
    matching matplotlib's 'Reds', 'Greens', and 'Blues' colormaps.
    color_idx: 2 = Red (BGR), 1 = Green (BGR), 0 = Blue (BGR)
    """
    inv = 255 - channel_2d
    out = np.empty((channel_2d.shape[0], channel_2d.shape[1], 3), dtype=np.uint8)
    out[:, :, 0] = inv
    out[:, :, 1] = inv
    out[:, :, 2] = inv
    out[:, :, color_idx] = 255
    return out

def decompose_video(
    video_path="video.mp4",
    out_dir="video_decomposition",
    max_frames=None,
    save_pngs=True,
    save_channel_pngs=True,
    save_csvs=True,
    csv_stride=1,
):
    if not os.path.exists(video_path):
        print(f"File not found: {video_path}")
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)
    png_dir = os.path.join(out_dir, "frame_pngs")
    csv_dir = os.path.join(out_dir, "frame_csvs")
    if save_pngs or save_channel_pngs:
        os.makedirs(png_dir, exist_ok=True)
    if save_csvs:
        os.makedirs(csv_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frames = min(total_frames, max_frames) if max_frames else total_frames

    # Disk space check
    _, _, free_bytes = shutil.disk_usage(out_dir)
    free_gb = free_bytes / (1024 ** 3)
    csv_frames_count = len(range(0, target_frames, csv_stride)) if save_csvs else 0
    est_csv_gb = (csv_frames_count * 3 * (width * height * 3.5)) / (1024 ** 3)

    print(f"=== DECOMPOSING VIDEO: {video_path} ===")
    print(f"Resolution: {width}x{height} | FPS: {fps} | Frames to process: {target_frames}/{total_frames}")
    print(f"Available Disk Space: {free_gb:.2f} GB | Estimated CSV Size ({csv_frames_count} frames @ stride {csv_stride}): {est_csv_gb:.2f} GB")

    if save_csvs and est_csv_gb > (free_gb - 1.0):
        print(f"\n[ABORT] Estimated CSV output ({est_csv_gb:.2f} GB) exceeds safe free disk space ({free_gb:.2f} GB).")
        print("Tip: Pass --csv-stride 30 (1 frame/sec), --max-frames 30, or point --out-dir to an external drive.")
        cap.release()
        sys.exit(1)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    paths = {
        "red": os.path.join(out_dir, "video_full_red_matrix.mp4"),
        "green": os.path.join(out_dir, "video_full_green_matrix.mp4"),
        "blue": os.path.join(out_dir, "video_full_blue_matrix.mp4"),
        "noise": os.path.join(out_dir, "video_noise_residual_15x.mp4"),
    }

    writers = {
        key: cv2.VideoWriter(path, fourcc, fps, (width, height))
        for key, path in paths.items()
    }

    frame_idx = 0
    csv_saved_count = 0
    while cap.isOpened() and frame_idx < target_frames:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        b_plane = frame_bgr[:, :, 0]
        g_plane = frame_bgr[:, :, 1]
        r_plane = frame_bgr[:, :, 2]

        red_vis = make_channel_tinted_frame(r_plane, color_idx=2)
        green_vis = make_channel_tinted_frame(g_plane, color_idx=1)
        blue_vis = make_channel_tinted_frame(b_plane, color_idx=0)

        # 1. Save full-color PNG and separate R, G, B channel PNGs per frame
        if save_pngs:
            cv2.imwrite(os.path.join(png_dir, f"video_frame{frame_idx:04d}_{height}x{width}.png"), frame_bgr)
        if save_channel_pngs:
            cv2.imwrite(os.path.join(png_dir, f"video_frame{frame_idx:04d}_R_{height}x{width}.png"), red_vis)
            cv2.imwrite(os.path.join(png_dir, f"video_frame{frame_idx:04d}_G_{height}x{width}.png"), green_vis)
            cv2.imwrite(os.path.join(png_dir, f"video_frame{frame_idx:04d}_B_{height}x{width}.png"), blue_vis)

        # 2. Save separate R, G, B integer matrices as CSVs
        if save_csvs and (frame_idx % csv_stride == 0):
            np.savetxt(os.path.join(csv_dir, f"video_frame{frame_idx:04d}_R_{height}x{width}.csv"), r_plane, delimiter=",", fmt="%d")
            np.savetxt(os.path.join(csv_dir, f"video_frame{frame_idx:04d}_G_{height}x{width}.csv"), g_plane, delimiter=",", fmt="%d")
            np.savetxt(os.path.join(csv_dir, f"video_frame{frame_idx:04d}_B_{height}x{width}.csv"), b_plane, delimiter=",", fmt="%d")
            csv_saved_count += 1

        # 3. Write channel-separated videos
        writers["red"].write(red_vis)
        writers["green"].write(green_vis)
        writers["blue"].write(blue_vis)

        # 4. Compute & write 15x Amplified High-Frequency Noise Residual video + per-frame PNG
        denoised = cv2.GaussianBlur(frame_bgr, (3, 3), 0)
        residual = np.abs(frame_bgr.astype(np.float32) - denoised.astype(np.float32))
        residual_amp = np.clip(residual * 15.0, 0, 255).astype(np.uint8)
        if save_channel_pngs:
            cv2.imwrite(os.path.join(png_dir, f"video_frame{frame_idx:04d}_noise15x_{height}x{width}.png"), residual_amp)
        writers["noise"].write(residual_amp)

        frame_idx += 1
        if frame_idx % 50 == 0 or frame_idx == target_frames:
            print(f"  Processed {frame_idx}/{target_frames} frames ({(frame_idx / target_frames) * 100:.1f}%)")

    cap.release()
    for w in writers.values():
        w.release()

    print("\n=== DECOMPOSITION COMPLETE ===")
    for label, p in paths.items():
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"  [{label.upper():5s} VIDEO] {p} ({size_mb:.2f} MB)")
    if save_pngs or save_channel_pngs:
        print(f"  [FRAME PNGS ] Saved per-frame RGB & channel PNGs in ./{png_dir}/")
    if save_csvs:
        print(f"  [FRAME CSVS ] Saved {csv_saved_count * 3} R/G/B CSV matrices in ./{csv_dir}/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Decompose video into R/G/B/noise videos, per-frame PNGs, and per-frame R/G/B CSVs.")
    parser.add_argument("filepath", nargs="?", default="video.mp4", help="Path to input video")
    parser.add_argument("--out-dir", default="video_decomposition", help="Output directory")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit total frames processed")
    parser.add_argument("--csv-stride", type=int, default=1, help="Save R/G/B CSVs every Nth frame (default: 1 = every frame)")
    parser.add_argument("--no-csv", action="store_true", help="Skip saving per-frame R/G/B CSV files")
    parser.add_argument("--no-png", action="store_true", help="Skip saving per-frame PNG files")
    args = parser.parse_args()

    decompose_video(
        video_path=args.filepath,
        out_dir=args.out_dir,
        max_frames=args.max_frames,
        save_pngs=not args.no_png,
        save_channel_pngs=not args.no_png,
        save_csvs=not args.no_csv,
        csv_stride=args.csv_stride,
    )

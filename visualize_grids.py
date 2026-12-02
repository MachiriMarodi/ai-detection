import os
import subprocess
import numpy as np
import cv2
import librosa
import librosa.display
import matplotlib.pyplot as plt

OUT_DIR = "raw_grids"
os.makedirs(OUT_DIR, exist_ok=True)

def save_annotated_16x16_grid(matrix_2d, title, out_path, cmap="viridis", fmt="{:d}"):
    """Renders a 16x16 matrix with the exact numeric value printed inside every cell."""
    patch = matrix_2d[:16, :16]
    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(patch, cmap=cmap)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    thresh = (patch.max() + patch.min()) / 2.0
    for i in range(patch.shape[0]):
        for j in range(patch.shape[1]):
            val = patch[i, j]
            text_color = "white" if val < thresh else "black"
            ax.text(j, i, fmt.format(val), ha="center", va="center", color=text_color, fontsize=7)

    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Column Index (X)")
    ax.set_ylabel("Row Index (Y)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()

def visualize_image_grids(image_path="image.jpg"):
    img_bgr = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Save full 1440x1440 CSV matrices for R, G, B, and Grayscale
    np.savetxt(f"{OUT_DIR}/image_full_R_1440x1440.csv", img_rgb[:, :, 0], delimiter=",", fmt="%d")
    np.savetxt(f"{OUT_DIR}/image_full_G_1440x1440.csv", img_rgb[:, :, 1], delimiter=",", fmt="%d")
    np.savetxt(f"{OUT_DIR}/image_full_B_1440x1440.csv", img_rgb[:, :, 2], delimiter=",", fmt="%d")

    # 2. Save 16x16 numeric cell grids (exact numbers inside each pixel)
    save_annotated_16x16_grid(img_rgb[:, :, 0], "Red Channel (Top-Left 16x16 Raw Pixel Values)", f"{OUT_DIR}/grid_16x16_red_values.png", cmap="Reds")
    save_annotated_16x16_grid(img_rgb[:, :, 1], "Green Channel (Top-Left 16x16 Raw Pixel Values)", f"{OUT_DIR}/grid_16x16_green_values.png", cmap="Greens")
    save_annotated_16x16_grid(img_rgb[:, :, 2], "Blue Channel (Top-Left 16x16 Raw Pixel Values)", f"{OUT_DIR}/grid_16x16_blue_values.png", cmap="Blues")

    # 3. Full RGB Channel Decomposition + Noise Residual Grid
    denoised = cv2.GaussianBlur(img_rgb, (3, 3), 0)
    residual = np.abs(img_rgb.astype(np.float32) - denoised.astype(np.float32))
    np.savetxt(f"{OUT_DIR}/image_full_noise_residual_R.csv", residual[:, :, 0], delimiter=",", fmt="%.2f")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes[0, 0].imshow(img_rgb); axes[0, 0].set_title("Original RGB Image (1440x1440)")
    axes[0, 1].imshow(img_rgb[:, :, 0], cmap="Reds"); axes[0, 1].set_title("Full Red Matrix (0-255)")
    axes[0, 2].imshow(img_rgb[:, :, 1], cmap="Greens"); axes[0, 2].set_title("Full Green Matrix (0-255)")
    axes[1, 0].imshow(img_rgb[:, :, 2], cmap="Blues"); axes[1, 0].set_title("Full Blue Matrix (0-255)")
    axes[1, 1].imshow(np.clip(residual * 15, 0, 255).astype(np.uint8)); axes[1, 1].set_title("High-Freq Noise Residual (15x Amplified)")

    fshift = np.fft.fftshift(np.fft.fft2(gray))
    mag_spec = 20 * np.log(np.abs(fshift) + 1e-8)
    axes[1, 2].imshow(mag_spec, cmap="inferno"); axes[1, 2].set_title("2D FFT Frequency Magnitude Grid")

    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/image_full_channel_decomposition.png", dpi=180)
    plt.close()
    print(f"[Saved image raw grids and full CSV matrices to ./{OUT_DIR}/]")

def visualize_video_and_audio_grids(video_path="video.mp4"):
    cap = cv2.VideoCapture(video_path)
    ret0, f0 = cap.read()
    ret1, f1 = cap.read()
    cap.release()

    if ret0 and ret1:
        f0_rgb = cv2.cvtColor(f0, cv2.COLOR_BGR2RGB)
        g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)

        diff = cv2.absdiff(g1, g0)
        flow = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        np.savetxt(f"{OUT_DIR}/video_frame0_R_1280x720.csv", f0_rgb[:, :, 0], delimiter=",", fmt="%d")
        np.savetxt(f"{OUT_DIR}/video_interframe_diff_1280x720.csv", diff, delimiter=",", fmt="%d")

        fig, axes = plt.subplots(1, 3, figsize=(15, 7))
        axes[0].imshow(f0_rgb); axes[0].set_title("Frame #0 RGB (720x1280)")
        axes[1].imshow(diff, cmap="hot"); axes[1].set_title("Inter-Frame Pixel Delta |F1 - F0|")
        axes[2].imshow(mag, cmap="magma"); axes[2].set_title("Optical Flow Motion Magnitude")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/video_temporal_grids.png", dpi=180)
        plt.close()

    # Audio Waveform & STFT Time-Frequency Grid
    wav_tmp = "tmp_vis.wav"
    subprocess.run(["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1", wav_tmp],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists(wav_tmp):
        y, sr = librosa.load(wav_tmp, sr=None)
        S_db = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        np.savetxt(f"{OUT_DIR}/audio_stft_db_matrix.csv", S_db, delimiter=",", fmt="%.2f")

        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        librosa.display.waveshow(y, sr=sr, ax=axes[0], color="#1f77b4")
        axes[0].set_title(f"1D Raw PCM Audio Waveform ({len(y):,} samples @ {sr} Hz)")
        img = librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="hz", ax=axes[1], cmap="magma")
        fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
        axes[1].set_title("2D STFT Time-Frequency Matrix (1025 Frequency Bins x Time Frames)")
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/audio_waveform_and_stft_grid.png", dpi=180)
        plt.close()
        os.remove(wav_tmp)

    print(f"[Saved video & audio grids to ./{OUT_DIR}/]")

if __name__ == "__main__":
    visualize_image_grids("image.jpg")
    visualize_video_and_audio_grids("video.mp4")

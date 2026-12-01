import os
import json
import subprocess
import numpy as np
import cv2
from PIL import Image, ExifTags
from scipy.stats import skew, kurtosis

IMAGE_PATH = "image.jpg"

def get_exiftool_metadata(filepath):
    """Extracts deep container, XMP, ICC profile, and C2PA/AI generation tags."""
    try:
        result = subprocess.run(
            ["exiftool", "-j", filepath],
            capture_output=True, text=True, check=True
        )
        return json.loads(result.stdout)[0]
    except Exception as e:
        return {"error": f"Exiftool failed: {e}"}

def analyze_frequency_spectrum(gray_img):
    """Computes 2D FFT magnitude spectrum stats to detect upsampling/grid artifacts."""
    f = np.fft.fft2(gray_img)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
    
    # Save visual spectrum for manual inspection
    norm_spec = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    cv2.imwrite("image_fft_spectrum.png", norm_spec)
    
    return {
        "fft_mean_energy": float(np.mean(magnitude_spectrum)),
        "fft_std_energy": float(np.std(magnitude_spectrum)),
        "fft_max_energy": float(np.max(magnitude_spectrum)),
        "spectrum_image_saved": "image_fft_spectrum.png"
    }

def analyze_noise_residual(img_bgr):
    """Extracts high-frequency noise residuals via Gaussian blur subtraction."""
    denoised = cv2.GaussianBlur(img_bgr, (3, 3), 0)
    residual = img_bgr.astype(np.float32) - denoised.astype(np.float32)
    return {
        "noise_std_per_channel_BGR": [float(np.std(residual[:, :, i])) for i in range(3)],
        "noise_kurtosis_per_channel_BGR": [float(kurtosis(residual[:, :, i].flatten())) for i in range(3)]
    }

def inspect_image(filepath):
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    print(f"=== ANALYZING IMAGE: {filepath} ===\n")
    
    # 1. File & Container Properties
    file_size = os.path.getsize(filepath)
    pil_img = Image.open(filepath)
    print(f"--- 1. Basic Container Info ---")
    print(f"File Size: {file_size / 1024:.2f} KB")
    print(f"Format: {pil_img.format} | Mode: {pil_img.mode} | Dimensions: {pil_img.size} (W x H)")
    print(f"Info Dictionary Keys (Chunks/ICC/DPI): {list(pil_img.info.keys())}")
    
    # 2. Deep Metadata (Camera EXIF, Software, AI Prompt/C2PA signatures)
    print(f"\n--- 2. Deep Metadata (ExifTool) ---")
    meta = get_exiftool_metadata(filepath)
    for k, v in meta.items():
        if k not in ["SourceFile", "Directory"]:
            print(f"  {k}: {v}")

    # 3. Pixel & Color Statistics
    img_bgr = cv2.imread(filepath)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    print(f"\n--- 3. Pixel & Color Distributions ---")
    for idx, channel in enumerate(["Blue", "Green", "Red"]):
        c_data = img_bgr[:, :, idx].flatten()
        print(f"  {channel} -> Mean: {np.mean(c_data):.2f}, Std: {np.std(c_data):.2f}, "
              f"Skew: {skew(c_data):.2f}, Kurtosis: {kurtosis(c_data):.2f}")
    
    print(f"  Saturation Mean: {np.mean(img_hsv[:, :, 1]):.2f} | Value (Brightness) Mean: {np.mean(img_hsv[:, :, 2]):.2f}")

    # 4. Sharpness & Edge Density
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges > 0) / edges.size
    print(f"\n--- 4. Texture & Sharpness ---")
    print(f"  Laplacian Variance (Sharpness/Blur metric): {laplacian_var:.2f}")
    print(f"  Canny Edge Density: {edge_density:.4f}")

    # 5. Noise & Frequency Domain
    print(f"\n--- 5. Forensic Signals (Noise & Frequency) ---")
    noise_stats = analyze_noise_residual(img_bgr)
    for k, v in noise_stats.items():
        print(f"  {k}: {v}")
        
    fft_stats = analyze_frequency_spectrum(gray)
    for k, v in fft_stats.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    inspect_image(IMAGE_PATH)
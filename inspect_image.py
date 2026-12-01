import os
import sys
import csv
import json
import argparse
import subprocess
import numpy as np
import cv2
from PIL import Image
from scipy.stats import skew, kurtosis

def get_exiftool_metadata(filepath):
    try:
        result = subprocess.run(
            ["exiftool", "-j", filepath],
            capture_output=True, text=True, check=True
        )
        return json.loads(result.stdout)[0]
    except Exception as e:
        return {"error": f"Exiftool failed: {e}"}

def inspect_raw_matrices(img_bgr, gray_img, fshift, magnitude_spectrum):
    """Dumps raw tensor shapes, memory strides, and top-left 5x5 matrix slices."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_ycbcr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)

    print("\n--- 6. Raw Tensor & Matrix Structures ---")
    print(f"  RGB Tensor Shape: {img_rgb.shape} (Height, Width, Channels) | Dtype: {img_rgb.dtype} | Strides: {img_rgb.strides}")
    print(f"  Total Raw Bytes in Memory: {img_rgb.nbytes:,} bytes")

    # Top-left 4x4 RGB pixel triplets [R, G, B]
    print("\n  [Raw RGB Matrix Slice - Top-Left 4x4 Pixels (R, G, B)]")
    for row in range(min(4, img_rgb.shape[0])):
        row_str = " ".join([f"[{p[0]:3d},{p[1]:3d},{p[2]:3d}]" for p in img_rgb[row, :4]])
        print(f"    Row {row}: {row_str}")

    # Individual R, G, B 5x5 channel matrices
    for idx, ch_name in enumerate(["Red (R)", "Green (G)", "Blue (B)"]):
        print(f"\n  [Raw {ch_name} Channel Matrix - Top-Left 5x5]")
        print(np.array2string(img_rgb[:5, :5, idx], prefix="    "))

    # Luminance (Y) plane 5x5
    print("\n  [Raw YCbCr Luminance (Y) Matrix - Top-Left 5x5]")
    print(np.array2string(img_ycbcr[:5, :5, 0], prefix="    "))

    # Center 5x5 of shifted 2D FFT (DC component is at center [H//2, W//2])
    cy, cx = gray_img.shape[0] // 2, gray_img.shape[1] // 2
    print(f"\n  [Raw 2D FFT Complex Spectrum - Center 3x3 around DC ({cy}, {cx})]")
    np.set_printoptions(precision=1, suppress=True, linewidth=120)
    print(np.array2string(fshift[cy-1:cy+2, cx-1:cx+2], prefix="    "))

    print(f"\n  [Raw 2D FFT Log-Magnitude Matrix - Center 5x5 around DC ({cy}, {cx})]")
    print(np.array2string(magnitude_spectrum[cy-2:cy+3, cx-2:cx+3], prefix="    "))

def analyze_frequency_spectrum(gray_img, save_spectrum=True):
    f = np.fft.fft2(gray_img)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)

    if save_spectrum:
        norm_spec = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        cv2.imwrite("image_fft_spectrum.png", norm_spec)

    stats = {
        "fft_mean_energy": float(np.mean(magnitude_spectrum)),
        "fft_std_energy": float(np.std(magnitude_spectrum)),
        "fft_max_energy": float(np.max(magnitude_spectrum)),
    }
    return stats, fshift, magnitude_spectrum

def analyze_noise_residual(img_bgr):
    denoised = cv2.GaussianBlur(img_bgr, (3, 3), 0)
    residual = img_bgr.astype(np.float32) - denoised.astype(np.float32)
    return {
        "noise_std_b": float(np.std(residual[:, :, 0])),
        "noise_std_g": float(np.std(residual[:, :, 1])),
        "noise_std_r": float(np.std(residual[:, :, 2])),
        "noise_kurt_b": float(kurtosis(residual[:, :, 0].flatten())),
        "noise_kurt_g": float(kurtosis(residual[:, :, 1].flatten())),
        "noise_kurt_r": float(kurtosis(residual[:, :, 2].flatten())),
    }, residual

def append_to_dataset(record, jsonl_path="image_dataset.jsonl", csv_path="image_dataset.csv"):
    with open(jsonl_path, "a", encoding="utf-8") as jf:
        jf.write(json.dumps(record) + "\n")

    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(record.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)

def inspect_image(filepath, label="unknown", show_raw=False, export=False):
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        sys.exit(1)

    print(f"=== ANALYZING IMAGE: {filepath} (Label: {label}) ===\n")

    file_size = os.path.getsize(filepath)
    pil_img = Image.open(filepath)
    print("--- 1. Basic Container Info ---")
    print(f"File Size: {file_size / 1024:.2f} KB")
    print(f"Format: {pil_img.format} | Mode: {pil_img.mode} | Dimensions: {pil_img.size} (W x H)")
    print(f"Info Dictionary Keys: {list(pil_img.info.keys())}")

    print("\n--- 2. Deep Metadata (ExifTool) ---")
    meta = get_exiftool_metadata(filepath)
    for k, v in meta.items():
        if k not in ["SourceFile", "Directory"]:
            print(f"  {k}: {v}")

    img_bgr = cv2.imread(filepath)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    b_data = img_bgr[:, :, 0].flatten()
    g_data = img_bgr[:, :, 1].flatten()
    r_data = img_bgr[:, :, 2].flatten()

    print("\n--- 3. Pixel & Color Distributions ---")
    for name, c_data in [("Blue", b_data), ("Green", g_data), ("Red", r_data)]:
        print(f"  {name} -> Mean: {np.mean(c_data):.2f}, Std: {np.std(c_data):.2f}, "
              f"Skew: {skew(c_data):.2f}, Kurtosis: {kurtosis(c_data):.2f}")

    sat_mean = float(np.mean(img_hsv[:, :, 1]))
    val_mean = float(np.mean(img_hsv[:, :, 2]))
    print(f"  Saturation Mean: {sat_mean:.2f} | Value (Brightness) Mean: {val_mean:.2f}")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float(np.sum(edges > 0) / edges.size)

    print("\n--- 4. Texture & Sharpness ---")
    print(f"  Laplacian Variance: {laplacian_var:.2f}")
    print(f"  Canny Edge Density: {edge_density:.4f}")

    print("\n--- 5. Forensic Signals (Noise & Frequency) ---")
    noise_stats, residual = analyze_noise_residual(img_bgr)
    for k, v in noise_stats.items():
        print(f"  {k}: {v:.4f}")

    fft_stats, fshift, mag_spec = analyze_frequency_spectrum(gray)
    for k, v in fft_stats.items():
        print(f"  {k}: {v:.4f}")

    if show_raw:
        inspect_raw_matrices(img_bgr, gray, fshift, mag_spec)
        print("\n  [Raw Noise Residual Matrix (Blue Channel) - Top-Left 5x5]")
        print(np.array2string(residual[:5, :5, 0], prefix="    "))

    if export:
        record = {
            "filename": os.path.basename(filepath),
            "label": label,
            "file_size_bytes": file_size,
            "width": pil_img.size[0],
            "height": pil_img.size[1],
            "has_exif": "Make" in meta or "Model" in meta,
            "profile_copyright": meta.get("ProfileCopyright", ""),
            "r_mean": float(np.mean(r_data)), "r_std": float(np.std(r_data)),
            "r_skew": float(skew(r_data)), "r_kurt": float(kurtosis(r_data)),
            "g_mean": float(np.mean(g_data)), "g_std": float(np.std(g_data)),
            "g_skew": float(skew(g_data)), "g_kurt": float(kurtosis(g_data)),
            "b_mean": float(np.mean(b_data)), "b_std": float(np.std(b_data)),
            "b_skew": float(skew(b_data)), "b_kurt": float(kurtosis(b_data)),
            "saturation_mean": sat_mean,
            "brightness_mean": val_mean,
            "laplacian_var": laplacian_var,
            "edge_density": edge_density,
            **noise_stats,
            **fft_stats
        }
        append_to_dataset(record)
        print(f"\n[Exported feature row to image_dataset.csv and image_dataset.jsonl]")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect image metadata, distributions, and raw matrices.")
    parser.add_argument("filepath", nargs="?", default="image.jpg", help="Path to image file")
    parser.add_argument("--label", default="unknown", help="Ground-truth label (e.g., real, ai)")
    parser.add_argument("--raw", action="store_true", help="Print raw RGB, YCbCr, noise, and FFT matrices")
    parser.add_argument("--export", action="store_true", help="Append extracted features to CSV/JSONL dataset")
    args = parser.parse_args()

    inspect_image(args.filepath, label=args.label, show_raw=args.raw, export=args.export)

import os
import sys
import csv
import json
import argparse
import subprocess
import numpy as np
import cv2
import librosa

TEMP_AUDIO_PATH = "extracted_audio.wav"

def get_ffprobe_streams(filepath):
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", filepath
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)

def analyze_gop_compression(filepath):
    """Extracts I/P/B frame counts, mean packet sizes, and GOP ratios via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet", "-select_streams", "v:0",
        "-show_entries", "frame=pict_type,pkt_size", "-of", "csv=p=0", filepath
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    sizes = {"I": [], "P": [], "B": []}
    for line in result.stdout.strip().splitlines():
        parts = line.strip().split(",")
        if len(parts) == 2 and parts[0].isdigit() and parts[1] in sizes:
            sizes[parts[1]].append(int(parts[0]))

    i_cnt, p_cnt, b_cnt = len(sizes["I"]), len(sizes["P"]), len(sizes["B"])
    total = i_cnt + p_cnt + b_cnt
    i_mean = float(np.mean(sizes["I"])) if i_cnt else 0.0
    p_mean = float(np.mean(sizes["P"])) if p_cnt else 0.0
    b_mean = float(np.mean(sizes["B"])) if b_cnt else 0.0

    return {
        "i_frame_count": i_cnt,
        "p_frame_count": p_cnt,
        "b_frame_count": b_cnt,
        "i_frame_mean_bytes": i_mean,
        "p_frame_mean_bytes": p_mean,
        "b_frame_mean_bytes": b_mean,
        "b_to_i_byte_ratio": float(b_mean / i_mean) if i_mean > 0 else 0.0,
        "mean_gop_length": float(total / i_cnt) if i_cnt > 0 else float(total),
    }

def analyze_temporal_frames(filepath, max_frames=150, show_raw=False):
    cap = cv2.VideoCapture(filepath)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    prev_gray = None
    frame_diffs = []
    flow_magnitudes = []
    brightness_series = []
    first_frame_rgb = None
    first_flow_matrix = None

    count = 0
    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if count == 0:
            first_frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness_series.append(np.mean(gray))

        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray)
            frame_diffs.append(np.mean(diff))

            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            if first_flow_matrix is None:
                first_flow_matrix = flow
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flow_magnitudes.append(np.mean(mag))

        prev_gray = gray
        count += 1

    cap.release()

    if show_raw and first_frame_rgb is not None:
        print("\n--- 4. Raw Video Tensor & Optical Flow Matrices ---")
        bytes_per_frame = first_frame_rgb.nbytes
        uncompressed_total_mb = (bytes_per_frame * total_frames) / (1024 * 1024)
        print(f"  Uncompressed 4D Video Tensor Shape: ({total_frames}, {height}, {width}, 3) | Dtype: {first_frame_rgb.dtype}")
        print(f"  Single Decoded Frame Memory: {bytes_per_frame:,} bytes | Full Uncompressed Stream: {uncompressed_total_mb:,.2f} MB")

        print("\n  [Frame #0 Raw RGB Matrix Slice - Top-Left 4x4 Pixels (R, G, B)]")
        for row in range(min(4, first_frame_rgb.shape[0])):
            row_str = " ".join([f"[{p[0]:3d},{p[1]:3d},{p[2]:3d}]" for p in first_frame_rgb[row, :4]])
            print(f"    Row {row}: {row_str}")

        if first_flow_matrix is not None:
            print(f"\n  [Dense Optical Flow Vector Field (Frame 0 -> Frame 1) Shape: {first_flow_matrix.shape}]")
            print("  [Horizontal Displacement (dx) - Top-Left 5x5 Pixels]")
            np.set_printoptions(precision=3, suppress=True, linewidth=120)
            print(np.array2string(first_flow_matrix[:5, :5, 0], prefix="    "))

    return {
        "fps": float(fps),
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "analyzed_frames": count,
        "mean_interframe_diff": float(np.mean(frame_diffs)) if frame_diffs else 0.0,
        "std_interframe_diff": float(np.std(frame_diffs)) if frame_diffs else 0.0,
        "mean_optical_flow_mag": float(np.mean(flow_magnitudes)) if flow_magnitudes else 0.0,
        "std_optical_flow_mag": float(np.std(flow_magnitudes)) if flow_magnitudes else 0.0,
        "brightness_flicker_std": float(np.std(brightness_series)) if brightness_series else 0.0
    }

def extract_and_analyze_audio(video_path, wav_path, show_raw=False):
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1", wav_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if not os.path.exists(wav_path):
        return {"audio_present": False}

    y, sr = librosa.load(wav_path, sr=None)
    duration = librosa.get_duration(y=y, sr=sr)

    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    f0, _, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7')
    )
    valid_f0 = f0[~np.isnan(f0)]

    if show_raw:
        print("\n--- 5. Raw Audio PCM Waveform & STFT Matrices ---")
        print(f"  1D Normalized Float32 PCM Array Shape: {y.shape} | Dtype: {y.dtype} | Min: {np.min(y):.4f}, Max: {np.max(y):.4f}")
        mid = len(y) // 2
        np.set_printoptions(precision=4, suppress=True, linewidth=120)
        print(f"  [Raw PCM Amplitude Samples (20 samples at midpoint index {mid})]")
        print("   ", np.array2string(y[mid:mid+20]))

        stft_mag = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        print(f"\n  [STFT Time-Frequency Magnitude Matrix Shape: {stft_mag.shape} (1025 Freq Bins x Time Frames)]")
        print("  [Lowest 5 Frequency Bins x First 6 Time Frames]")
        print(np.array2string(stft_mag[:5, :6], prefix="    "))

    os.remove(wav_path)

    return {
        "audio_present": True,
        "sample_rate_hz": int(sr),
        "audio_duration_sec": float(duration),
        "rms_energy_mean": float(np.mean(rms)),
        "rms_dynamic_range_db": float(20 * np.log10((np.max(rms) + 1e-8) / (np.min(rms) + 1e-8))),
        "zero_crossing_rate_mean": float(np.mean(zcr)),
        "spectral_centroid_mean_hz": float(np.mean(spectral_centroid)),
        "spectral_rolloff_85_hz": float(np.mean(spectral_rolloff)),
        "spectral_flatness_mean": float(np.mean(spectral_flatness)),
        "mfcc_1_mean": float(np.mean(mfccs[0])),
        "mfcc_2_mean": float(np.mean(mfccs[1])),
        "mfcc_3_mean": float(np.mean(mfccs[2])),
        "mfcc_4_mean": float(np.mean(mfccs[3])),
        "mfcc_5_mean": float(np.mean(mfccs[4])),
        "pitch_f0_mean_hz": float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0.0,
        "pitch_f0_std_hz": float(np.std(valid_f0)) if len(valid_f0) > 0 else 0.0
    }

from deduplicate_datasets import upsert_record

def append_to_dataset(record, jsonl_path="video_dataset.jsonl", csv_path="video_dataset.csv"):
    upsert_record(record, jsonl_path=jsonl_path, csv_path=csv_path, key="filename")

def inspect_video(filepath, label="unknown", max_frames=150, show_raw=False, export=False):
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        sys.exit(1)

    print(f"=== ANALYZING VIDEO & AUDIO: {filepath} (Label: {label}) ===\n")

    print("--- 1. Container & Stream Metadata (FFprobe) ---")
    probe = get_ffprobe_streams(filepath)
    fmt = probe.get("format", {})
    print(f"  Container: {fmt.get('format_long_name')} | Duration: {fmt.get('duration')}s | Bitrate: {fmt.get('bit_rate')} bps")
    if "tags" in fmt:
        print(f"  Container Tags: {fmt['tags']}")

    video_codec = ""
    audio_codec = ""
    for stream in probe.get("streams", []):
        codec_type = stream.get("codec_type")
        print(f"\n  [Stream #{stream.get('index')} - {codec_type.upper()}]")
        if codec_type == "video":
            video_codec = stream.get("codec_name", "")
            print(f"    Codec: {video_codec} ({stream.get('profile')}) | Pixel Format: {stream.get('pix_fmt')}")
            print(f"    Resolution: {stream.get('width')}x{stream.get('height')} | FPS: {stream.get('r_frame_rate')} | Bitrate: {stream.get('bit_rate')} bps")
        elif codec_type == "audio":
            audio_codec = stream.get("codec_name", "")
            print(f"    Codec: {audio_codec} | Sample Rate: {stream.get('sample_rate')} Hz | Channels: {stream.get('channels')}")

    print(f"\n--- 2. Temporal Visual Consistency (First {max_frames} Frames) ---")
    gop_stats = analyze_gop_compression(filepath)
    temporal_stats = analyze_temporal_frames(filepath, max_frames=max_frames, show_raw=show_raw)
    for k, v in temporal_stats.items():
        print(f"  {k}: {v}")

    print("\n--- 3. Audio Signal & Spectral Characteristics ---")
    audio_stats = extract_and_analyze_audio(filepath, TEMP_AUDIO_PATH, show_raw=show_raw)
    for k, v in audio_stats.items():
        print(f"  {k}: {v}")

    if export:
        record = {
            "filename": os.path.basename(filepath),
            "label": label,
            "file_size_bytes": os.path.getsize(filepath),
            "container_bitrate": int(fmt.get("bit_rate", 0)),
            "video_codec": video_codec,
            "audio_codec": audio_codec,
            **gop_stats,
            **temporal_stats,
            **audio_stats
        }
        append_to_dataset(record)
        print(f"\n[Exported feature row to video_dataset.csv and video_dataset.jsonl]")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect video/audio streams, temporal stats, and raw tensors.")
    parser.add_argument("filepath", nargs="?", default="video.mp4", help="Path to video file")
    parser.add_argument("--label", default="unknown", help="Ground-truth label (e.g., real, ai)")
    parser.add_argument("--max-frames", type=int, default=150, help="Number of frames to analyze")
    parser.add_argument("--raw", action="store_true", help="Print raw RGB frame, optical flow, PCM, and STFT matrices")
    parser.add_argument("--export", action="store_true", help="Append extracted features to CSV/JSONL dataset")
    args = parser.parse_args()

    inspect_video(args.filepath, label=args.label, max_frames=args.max_frames, show_raw=args.raw, export=args.export)

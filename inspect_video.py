import os
import json
import subprocess
import numpy as np
import cv2
import librosa

VIDEO_PATH = "video.mp4"
TEMP_AUDIO_PATH = "extracted_audio.wav"

def get_ffprobe_streams(filepath):
    """Extracts exact container, video codec, audio codec, bitrate, and GOP metadata."""
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", filepath
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)

def analyze_temporal_frames(filepath, max_frames=150):
    """Analyzes inter-frame pixel differences, luminance flicker, and optical flow."""
    cap = cv2.VideoCapture(filepath)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    prev_gray = None
    frame_diffs = []
    flow_magnitudes = []
    brightness_series = []
    
    count = 0
    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness_series.append(np.mean(gray))
        
        if prev_gray is not None:
            # 1. Absolute pixel difference (detects unnatural morphing/flicker)
            diff = cv2.absdiff(gray, prev_gray)
            frame_diffs.append(np.mean(diff))
            
            # 2. Dense Optical Flow (detects unnatural motion trajectories)
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flow_magnitudes.append(np.mean(mag))
            
        prev_gray = gray
        count += 1
        
    cap.release()
    
    return {
        "fps": fps,
        "total_frames": total_frames,
        "analyzed_frames": count,
        "mean_interframe_diff": float(np.mean(frame_diffs)) if frame_diffs else 0,
        "std_interframe_diff": float(np.std(frame_diffs)) if frame_diffs else 0,
        "mean_optical_flow_mag": float(np.mean(flow_magnitudes)) if flow_magnitudes else 0,
        "std_optical_flow_mag": float(np.std(flow_magnitudes)) if flow_magnitudes else 0,
        "brightness_flicker_std": float(np.std(brightness_series)) if brightness_series else 0
    }

def extract_and_analyze_audio(video_path, wav_path):
    """Extracts raw PCM audio via ffmpeg and inspects acoustic/spectral features."""
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1", wav_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    if not os.path.exists(wav_path):
        return {"error": "No audio stream found or extraction failed."}

    y, sr = librosa.load(wav_path, sr=None)
    duration = librosa.get_duration(y=y, sr=sr)
    
    # Acoustic & Spectral Features
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    
    # Pitch / Fundamental Frequency (F0) tracking (AI voices often have overly uniform F0)
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7')
    )
    valid_f0 = f0[~np.isnan(f0)]
    
    # Clean up temporary wav file
    os.remove(wav_path)
    
    return {
        "sample_rate_hz": sr,
        "duration_sec": float(duration),
        "rms_energy_mean": float(np.mean(rms)),
        "rms_dynamic_range_db": float(20 * np.log10((np.max(rms) + 1e-8) / (np.min(rms) + 1e-8))),
        "zero_crossing_rate_mean": float(np.mean(zcr)),
        "spectral_centroid_mean_hz": float(np.mean(spectral_centroid)),
        "spectral_rolloff_85_hz": float(np.mean(spectral_rolloff)),
        "spectral_flatness_mean": float(np.mean(spectral_flatness)),
        "mfcc_1_to_5_means": [float(np.mean(mfccs[i])) for i in range(5)],
        "pitch_f0_mean_hz": float(np.mean(valid_f0)) if len(valid_f0) > 0 else 0,
        "pitch_f0_std_hz": float(np.std(valid_f0)) if len(valid_f0) > 0 else 0
    }

def inspect_video(filepath):
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    print(f"=== ANALYZING VIDEO & AUDIO: {filepath} ===\n")
    
    # 1. Container & Codec Stream Architecture
    print("--- 1. Container & Stream Metadata (FFprobe) ---")
    probe = get_ffprobe_streams(filepath)
    fmt = probe.get("format", {})
    print(f"  Container Format: {fmt.get('format_long_name')} | Duration: {fmt.get('duration')}s | Bitrate: {fmt.get('bit_rate')} bps")
    if "tags" in fmt:
        print(f"  Container Tags (Encoder/Creation Time): {fmt['tags']}")
        
    for stream in probe.get("streams", []):
        codec_type = stream.get("codec_type")
        print(f"\n  [Stream #{stream.get('index')} - {codec_type.upper()}]")
        if codec_type == "video":
            print(f"    Codec: {stream.get('codec_name')} ({stream.get('profile')})")
            print(f"    Resolution: {stream.get('width')}x{stream.get('height')} | Pixel Format: {stream.get('pix_fmt')}")
            print(f"    Frame Rate: {stream.get('r_frame_rate')} | Bitrate: {stream.get('bit_rate')} bps")
        elif codec_type == "audio":
            print(f"    Codec: {stream.get('codec_name')} | Sample Rate: {stream.get('sample_rate')} Hz")
            print(f"    Channels: {stream.get('channels')} ({stream.get('channel_layout')}) | Bitrate: {stream.get('bit_rate')} bps")

    # 2. Temporal Visual Analysis
    print("\n--- 2. Temporal Visual Consistency (First 150 Frames) ---")
    temporal_stats = analyze_temporal_frames(filepath, max_frames=150)
    for k, v in temporal_stats.items():
        print(f"  {k}: {v}")

    # 3. Audio Waveform & Spectral Analysis
    print("\n--- 3. Audio Signal & Spectral Characteristics ---")
    audio_stats = extract_and_analyze_audio(filepath, TEMP_AUDIO_PATH)
    for k, v in audio_stats.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    inspect_video(VIDEO_PATH)
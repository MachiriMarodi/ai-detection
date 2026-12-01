# AI-Detection Media Forensics Starter

Tools for inspecting structural, statistical, spectral, and raw tensor properties of images and video/audio streams for AI-generated media detection.

## Scripts

- `inspect_image.py`: Extracts EXIF/ICC metadata, RGB/HSV distributions, Laplacian sharpness, Gaussian noise residuals, 2D FFT spectra, and raw RGB/YCbCr/FFT matrices.
- `inspect_video.py`: Extracts FFprobe stream topologies, inter-frame pixel deltas, dense optical flow vectors, 1D PCM audio waveforms, STFT spectrograms, MFCCs, and pitch (`F0`) statistics.
- `inspect_raw_bytes.py`: Parses raw hex headers, JPEG marker segments (including 8x8 DCT quantization tables), and MP4/ISO-BMFF atom trees (`ftyp`, `moov`, `mdat`).

## Setup

    sudo apt update && sudo apt install -y exiftool ffmpeg
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

## Usage

    python inspect_image.py image.jpg --label real --raw --export
    python inspect_video.py video.mp4 --label real --raw --export
    python inspect_raw_bytes.py image.jpg
    python inspect_raw_bytes.py video.mp4

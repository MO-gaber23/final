# NeuroVive

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?style=for-the-badge&logo=python)
![ONNX](https://img.shields.io/badge/ONNX-1.23.2-green?style=for-the-badge&logo=onnx)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128.1-009688?style=for-the-badge&logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

**AI-Powered Parkinson's Disease Detection from Voice Analysis**

*Advanced deep learning system for early detection of Parkinson's Disease through speech pattern recognition*

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [API Reference](#-api-reference) • [Documentation](#-documentation)

</div>

---

## Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage](#-usage)
  - [REST API](#1-rest-api-recommended)
  - [Python SDK](#2-python-sdk)
- [API Reference](#-api-reference)
- [Configuration](#-configuration)
- [Model Information](#-model-information)
- [Performance](#-performance)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)

---

## Overview

**NeuroVox** is a state-of-the-art deep learning system designed to detect Parkinson's Disease (PD) through voice analysis. By analyzing acoustic features and speech patterns characteristic of PD patients, NeuroVox provides a non-invasive, automated screening tool that can assist healthcare professionals in early diagnosis.

### Why NeuroVox?

- **Non-Invasive**: Simple voice recording - no physical examination required
- **Fast**: Results in under 1 second
- **Accurate**: Clinical-grade CNN model optimized for PD detection
- **Accessible**: Easy-to-use REST API and Python SDK
- **Flexible**: Runs on both GPU and CPU environments

### Technical Foundation

NeuroVox leverages cutting-edge technologies:

- **Deep Learning**: Pre-trained Convolutional Neural Network (CNN)
- **Audio Processing**: Mel-Spectrogram feature extraction via Librosa
- **ONNX Runtime**: Optimized cross-platform inference engine
- **FastAPI**: Modern, high-performance REST API
- **GPU Acceleration**: CUDA support with automatic CPU fallback

---

## Features

### Core Capabilities

| Feature | Description |
|---------|-------------|
| **Fast Inference** | ONNX-optimized model delivers results in <100ms (GPU) or <500ms (CPU) |
| **Professional Audio** | Industry-standard Librosa processing with automatic normalization |
| **REST API** | Production-ready FastAPI endpoints for seamless integration |
| **GPU/CPU Support** | Automatic hardware detection with intelligent fallback |
| **Probability Scores** | Confidence levels for transparent decision-making |
| **Robust Error Handling** | Comprehensive validation and error management |

### Input/Output

- **Supported Formats**: WAV audio files (mono, 22,050 Hz)
- **Output**: Binary classification (PD/HC) + probability score (0-1)
- **Processing Time**: 6-second audio clips

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        NeuroVox System                      │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐      ┌──────────────┐      ┌──────────┐   │
│  │   REST API   │ ──── │  Predictor   │ ──── │   ONNX   │   │
│  │   (FastAPI)  │      │    Engine    │      │   Model  │   │
│  └──────────────┘      └──────────────┘      └──────────┘   │
│         │                      │                     │      │
│         │                      │                     │      │
│  ┌──────▼──────┐      ┌────────▼────────┐   ┌────────▼──┐   │
│  │   Upload    │      │  Preprocessing  │   │ Inference │   │
│  │   Handler   │      │   (Librosa)     │   │  Runtime  │   │
│  └─────────────┘      └─────────────────┘   └───────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Project Structure

```
NeuroVox/
├── src/
│   ├── api/
│   │   ├── main.py              # FastAPI application entry point
│   │   ├── endpoint.py          # REST API endpoints
│   │   └── __init__.py
│   ├── inference/
│   │   ├── predictor.py         # Core prediction engine (NeuroVoxPredictor)
│   │   └── __init__.py
│   ├── constant/
│   │   ├── constant.py          # Configuration constants
│   │   └── __init__.py
│   └── __init__.py
├── checkpoint/
│   └── best_model.onnx          # Pre-trained ONNX model
├── requirements.txt          # Python dependencies
├── LICENSE                   # MIT License
└── README.md                 # This file
```

---

## Installation

### Prerequisites

| Requirement | Version | Optional |
|-------------|---------|----------|
| Python | 3.12+ | ❌ Required |
| CUDA Toolkit | 11.0+ | ✅ For GPU |
| cuDNN | Compatible | ✅ For GPU |
| RAM | 4GB+ | ❌ Required |

### Step 1: Clone the Repository

```bash
git clone https://github.com/A-Ahmed-I/NeuroVox.git
cd NeuroVox
```

### Step 2: Create Virtual Environment

**Linux/macOS:**
```bash
python3.12 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "from src.inference.predictor import NeuroVoxPredictor; print('✅ Installation successful!')"
```

---

## Quick Start

### 30-Second Demo

```python
from src.inference.predictor import NeuroVoxPredictor

# Initialize the predictor
predictor = NeuroVoxPredictor("checkpoint/best_model.onnx")

# Run prediction
label, probability = predictor.predict("your_audio.wav")

# Display results
print(f"Diagnosis: {label}")
print(f"Confidence: {probability:.2%}")
```

**Output Example:**
```
Diagnosis: PD
Confidence: 94.32%
```

---

## Usage

### 1. REST API (Recommended)

The FastAPI-based REST API provides the easiest integration for production systems.

#### Start the Server

```bash
python -m src.api.main
```

Server will start at: **`http://localhost:8000`**

#### Interactive Documentation

Access the auto-generated API docs:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

#### Make Predictions

**Using cURL:**
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@audio_sample.wav"
```

**Using Python Requests:**
```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("audio_sample.wav", "rb")}

response = requests.post(url, files=files)
result = response.json()

print(f"Label: {result['label']}")
print(f"Probability: {result['probability']}")
```

**Response Format:**
```json
{
  "label": "PD",
  "probability": 0.9432,
  "timestamp": "2026-02-05T14:30:00Z"
}
```

---


## API Reference

### NeuroVoxPredictor Class

```python
class NeuroVoxPredictor:
    """Main inference engine for Parkinson's Disease detection."""
    
    def __init__(self, model_path: str):
        """
        Initialize the predictor with an ONNX model.
        
        Args:
            model_path (str): Path to the ONNX model file
            
        Raises:
            FileNotFoundError: If model file doesn't exist
            RuntimeError: If ONNX Runtime initialization fails
        """
        
    def preprocess(self, audio_path: str) -> np.ndarray:
        """
        Preprocess audio file into model input format.
        
        Args:
            audio_path (str): Path to WAV audio file
            
        Returns:
            np.ndarray: Preprocessed tensor (1, 1, 40, time_steps)
            
        Raises:
            FileNotFoundError: If audio file doesn't exist
            ValueError: If audio format is invalid
        """
        
    def predict(self, audio_path: str) -> tuple[str, float]:
        """
        Predict Parkinson's Disease from audio file.
        
        Args:
            audio_path (str): Path to WAV audio file
            
        Returns:
            tuple[str, float]: (label, probability)
                - label: "PD" (Parkinson's) or "HC" (Healthy Control)
                - probability: Confidence score [0.0 - 1.0]
                
        Example:
            >>> predictor = NeuroVoxPredictor("model.onnx")
            >>> label, prob = predictor.predict("audio.wav")
            >>> print(f"{label}: {prob:.2%}")
            PD: 94.32%
        """
```

### REST API Endpoints

#### POST `/predict`

**Description**: Upload audio file and get PD prediction

**Request:**
```http
POST /predict HTTP/1.1
Host: localhost:8000
Content-Type: multipart/form-data

file: <binary-wav-file>
```

**Response:**
```json
{
  "label": "PD",
  "probability": 0.9432
}
```

**Status Codes:**
- `200 OK`: Successful prediction
- `400 Bad Request`: Invalid file format or missing file
- `500 Internal Server Error`: Model inference error

---

## Configuration

### Audio Processing Parameters

Edit `src/constant/constant.py`:

```python
# Audio Configuration
sample_rate = 22050         # Sampling frequency (Hz)
duration = 6                # Audio clip length (seconds)
n_mel = 40                  # Mel-frequency bins
n_fft = 1024               # FFT window size
hop_length = 256           # Samples between frames

# Model Configuration
model_path = "checkpoint/best_model.onnx"

# Inference Providers (Priority order)
providers = [
    "CUDAExecutionProvider",     # GPU (if available)
    "CPUExecutionProvider"       # CPU (fallback)
]
```

### Parameter Guide

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| `sample_rate` | 22050 | 8000-48000 | Higher = better quality, slower processing |
| `duration` | 6 | 3-10 | Audio clip length in seconds |
| `n_mel` | 40 | 20-128 | Frequency resolution (more = finer detail) |
| `n_fft` | 1024 | 512-4096 | FFT window (power of 2) |
| `hop_length` | 256 | 128-512 | Time resolution (smaller = finer) |

### Hardware Acceleration

**Force CPU-only mode:**
```python
providers = ["CPUExecutionProvider"]
```

**Verify GPU availability:**
```python
import onnxruntime as ort
print("Available providers:", ort.get_available_providers())
```

---



### Specifications

| Property | Value |
|----------|-------|
| **Type** | Convolutional Neural Network (CNN) |
| **Framework** | ONNX 1.23.2 |
| **Input Shape** | (batch, 1, 40, 264) |
| **Input Type** | Float32 |
| **Output Shape** | (batch, 1) |
| **Output Type** | Float32 (Sigmoid) |
| **Parameters** | ~500K trainable |
| **Model Size** | ~2MB |

### Decision Threshold

- **Probability > 0.5** → **PD** (Parkinson's Disease)
- **Probability ≤ 0.5** → **HC** (Healthy Control)

### Training Details

- **Dataset**: Clinical voice recordings from PD patients and healthy controls
- **Optimization**: Adam optimizer with cross-entropy loss
- **Augmentation**: Time stretching, pitch shifting, noise injection

---


## Processing Pipeline

```mermaid
graph LR
    A[WAV File] --> B[Load Audio]
    B --> C[Normalize to 6s]
    C --> D[Extract Mel-Spectrogram]
    D --> E[Reshape Tensor]
    E --> F[ONNX Inference]
    F --> G[Sigmoid Activation]
    G --> H[Classification]
    H --> I[Return Label + Probability]
```

### Step-by-Step Breakdown

1. **Audio Loading**: Load WAV file at 22,050 Hz mono
2. **Length Normalization**: Pad (zeros) or truncate to 132,300 samples (6s)
3. **Feature Extraction**: Compute Mel-Spectrogram (40 bands)
4. **Tensor Formatting**: Reshape to (1, 1, 40, time_steps)
5. **Model Inference**: Feed through ONNX CNN model
6. **Activation**: Apply sigmoid to get probability
7. **Classification**: Threshold at 0.5 to determine label

---

## Troubleshooting

### Common Issues

#### Issue: "CUDA provider not available"

**Solution:**
```bash
# Check CUDA installation
nvidia-smi

# Verify ONNX Runtime GPU support
python -c "import onnxruntime as ort; print(ort.get_available_providers())"

# Install GPU version if needed
pip install onnxruntime-gpu==1.23.2
```

---

#### Issue: "Audio file not supported"

**Solution:**
```bash
# Convert to WAV using FFmpeg
ffmpeg -i input.mp3 -ar 22050 -ac 1 output.wav

# Or use Python
from pydub import AudioSegment
audio = AudioSegment.from_file("input.mp3")
audio.export("output.wav", format="wav")
```

---

#### Issue: "Model file not found"

**Solution:**
```bash
# Verify file exists
ls -lh checkpoint/best_model.onnx

# Check path in constant.py
cat src/constant/constant.py | grep model_path
```

---

#### Issue: "Memory error during inference"

**Solution:**
```python
# Reduce batch size or use CPU
from src.constant import constant
constant.providers = ["CPUExecutionProvider"]
```

---

### Error Messages

| Error | Cause | Fix |
|-------|-------|-----|
| `FileNotFoundError` | Missing model/audio | Check file paths |
| `RuntimeError: ONNX` | Model load fail | Verify ONNX file integrity |
| `ValueError: shape` | Wrong audio format | Convert to mono WAV |
| `CUDA out of memory` | GPU overload | Switch to CPU provider |


---

## Contributing

We welcome contributions! Here's how you can help:

### Contribution Guidelines

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/AmazingFeature`)
3. **Commit** your changes (`git commit -m 'Add AmazingFeature'`)
4. **Push** to the branch (`git push origin feature/AmazingFeature`)
5. **Open** a Pull Request

### Development Setup

```bash
# Clone your fork
git clone https://github.com/A-Ahmed-I/NeuroVox.git
cd NeuroVox

# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Check code style
flake8 src/
black src/
```

### Areas for Contribution

- Bug fixes
- Documentation improvements
- New features
- Test coverage
- Internationalization
- Performance optimization

---

## License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

### MIT License Summary

```
✅ Commercial use
✅ Modification
✅ Distribution
✅ Private use
❌ Liability
❌ Warranty
```

---

## Acknowledgments

### Built With

- [**Librosa**](https://librosa.org/) - Audio and music analysis
- [**ONNX Runtime**](https://onnxruntime.ai/) - Cross-platform ML inference
- [**FastAPI**](https://fastapi.tiangolo.com/) - Modern Python web framework
- [**NumPy**](https://numpy.org/) - Scientific computing
- [**scikit-learn**](https://scikit-learn.org/) - Machine learning utilities

### Research & Inspiration

This project builds upon research in voice-based PD detection:
- Speech analysis techniques for neurodegenerative diseases
- Deep learning approaches to medical diagnosis
- Mel-Spectrogram representations for audio classification

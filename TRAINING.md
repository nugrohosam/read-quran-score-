# PyTorch Model Training Guide

## Overview

This system uses a **CNN + BiLSTM** deep learning model for Quranic tajweed and phoneme detection. The model is built with PyTorch and can be trained on the Kaggle Quran Recitation dataset.

## Architecture

```
Audio Input → Mel Spectrogram → CNN → BiLSTM → Attention → Multi-Task Heads
                                                        ↓
                                    ┌──────────────────┴───────────────┐
                                    ↓              ↓                 ↓
                                Phoneme      Tajweed          Makhraj
                               (32 classes)  (11 classes)    (5 classes)
```

### Model Components

1. **CNN Frontend**: Extracts local patterns from spectrograms
   - 4 convolutional blocks
   - Batch normalization + ReLU
   - Adaptive pooling

2. **BiLSTM**: Captures temporal dependencies
   - 2-3 layers
   - Bidirectional processing
   - Dropout for regularization

3. **Attention**: Focuses on important time steps
   - Self-attention mechanism
   - Context aggregation

4. **Multi-Task Heads**: Predicts three tasks simultaneously
   - Phoneme classification (32 Arabic letters + hamzas)
   - Tajweed rule detection (11 rules)
   - Makhraj classification (5 categories)

## Dataset Setup

### 1. Download Kaggle Dataset

```bash
# Install Kaggle CLI
pip install kaggle

# Configure API key (from Kaggle account settings)
mkdir -p ~/.kaggle
echo '{"username":"YOUR_USERNAME","key":"YOUR_API_KEY"}' > ~/.kaggle/kaggle.json

# Download dataset
kaggle datasets download -d annealdahi/quran-recitation

# Extract
unzip quran-recitation.zip -d data/raw
```

### 2. Prepare Dataset Structure

```bash
cd backend
python -m app.ml.dataset --prepare data/raw data/quran_dataset
```

Expected structure:
```
data/quran_dataset/
├── audio/
│   ├── recitation_0001.mp3
│   ├── recitation_0002.mp3
│   └── ...
├── labels/
│   ├── annotations.json
│   └── phonemes.json
└── metadata.json
```

### 3. Create Labels (Optional)

If the Kaggle dataset doesn't include labels, you'll need to annotate:

```python
# Example: data/quran_dataset/labels/surah_001_ayah_001.json
{
  "phonemes": [
    {"start_time": 0.0, "end_time": 0.15, "label_id": 1},  # 'ب'
    {"start_time": 0.15, "end_time": 0.25, "label_id": 0},  # 'ِ'
    {"start_time": 0.25, "end_time": 0.40, "label_id": 14}, # 'س'
    ...
  ],
  "tajweed": [
    {"start_time": 0.0, "end_time": 0.4, "label_id": 1},  # ghunnah
    ...
  ],
  "makhraj": [
    {"start_time": 0.0, "end_time": 0.4, "label_id": 2},  # shafatan
    ...
  ]
}
```

## Training

### 1. Install Dependencies

```bash
cd backend
pip install -r requirements.txt
```

Required packages:
- `torch>=2.0.0` - PyTorch
- `librosa>=0.10.0` - Audio processing
- `tqdm>=4.65.0` - Progress bars
- `tensorboard>=2.12.0` - Training visualization

### 2. Start Training

```bash
# Basic training
python -m app.ml.train \
    --data_dir ../data/quran_dataset \
    --epochs 50 \
    --batch_size 8

# With GPU and custom settings
python -m app.ml.train \
    --data_dir ../data/quran_dataset \
    --model_size base \
    --epochs 100 \
    --batch_size 16 \
    --lr 1e-3 \
    --device cuda \
    --checkpoint_dir ./checkpoints

# Resume from checkpoint
python -m app.ml.train \
    --data_dir ../data/quran_dataset \
    --resume ./checkpoints/latest.pt \
    --epochs 50
```

### 3. Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_dir` | Required | Path to dataset |
| `--model_size` | `base` | `tiny`, `base`, or `large` |
| `--epochs` | `50` | Number of training epochs |
| `--batch_size` | `8` | Batch size (adjust based on GPU) |
| `--lr` | `1e-3` | Learning rate |
| `--device` | `auto` | `cuda`, `cpu`, or `auto` |
| `--checkpoint_dir` | `./checkpoints` | Save directory |
| `--resume` | `None` | Resume from checkpoint |

### 4. Monitor Training

```bash
# TensorBoard
tensorboard --logdir ./logs

# Or watch checkpoints
watch -n 1 ls -lh checkpoints/
```

### 5. Model Sizes

| Size | Parameters | LSTM Hidden | LSTM Layers | Best For |
|------|------------|-------------|-------------|----------|
| `tiny` | ~500K | 128 | 1 | Quick testing, CPU |
| `base` | ~2M | 256 | 2 | Good balance |
| `large` | ~8M | 512 | 3 | Best accuracy, GPU |

## Inference

### Using the Trained Model

Once trained, the model is automatically used by the backend:

```bash
# Start backend (will load checkpoints/best.pt if available)
cd backend
uvicorn app.main:app --reload
```

The backend will:
1. Look for `checkpoints/best.pt`
2. Load the model
3. Use it for evaluation
4. Fall back to signal processing if model not found

### Manual Inference

```python
from app.services.model_inference import get_inference_service
import librosa

# Load model
service = get_inference_service(model_path='./checkpoints/best.pt')

# Load audio
audio, sr = librosa.load('recitation.wav', sr=16000)

# Run inference
results = service.infer(audio)

print(f"Predicted phonemes: {results['phonemes']}")
print(f"Tajweed rules: {results['tajweed']}")
print(f"Makhraj: {results['makhraj']}")
```

## Export to ONNX (for Mobile)

```python
import torch
from app.ml.models import create_model

# Create model
model = create_model('base')
model.load_state_dict(torch.load('checkpoints/best.pt')['model_state_dict'])
model.eval()

# Export to ONNX
dummy_input = torch.randn(1, 1, 128, 500)  # (batch, channels, mel, time)
torch.onnx.export(
    model,
    dummy_input,
    'tajweed_model.onnx',
    input_names=['spectrogram'],
    output_names=['phonemes', 'tajweed', 'makhraj'],
    dynamic_axes={
        'spectrogram': {0: 'batch', 3: 'time'},
        'phonemes': {0: 'batch', 1: 'time'},
        'tajweed': {0: 'batch', 1: 'time'},
        'makhraj': {0: 'batch', 1: 'time'}
    }
)
```

## Troubleshooting

### Out of Memory

- Reduce `--batch_size`
- Use smaller `--model_size`
- Enable gradient checkpointing

### Poor Accuracy

- More training epochs
- More labeled data
- Adjust loss weights (`--phoneme_weight`, etc.)
- Try different learning rates

### Model Not Loading

- Check PyTorch version compatibility
- Verify checkpoint exists
- Check device (CPU vs GPU)

### Slow Training

- Use GPU if available
- Reduce audio duration in dataset
- Use smaller model size
- Increase `num_workers`

## Next Steps

1. **Collect More Data**: More labeled recitations = better accuracy
2. **Data Augmentation**: Add pitch shift, time stretch, noise
3. **Hyperparameter Tuning**: Learning rate, loss weights, model size
4. **Ensemble Models**: Combine multiple models for better predictions
5. **Post-Processing**: Add language model for better context

## References

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [CNN+BiLSTM for Speech Recognition](https://arxiv.org/abs/1510.03420)
- [Attention Mechanisms](https://arxiv.org/abs/1409.0473)
- [Quranic Arabic Linguistics](https://arabic.cri.hu-berlin.de/

## Credits

- Dataset: [Kaggle - Quran Recitation](https://www.kaggle.com/datasets/annealdahi/quran-recitation)
- Architecture: Inspired by [DeepSpeech](https://arxiv.org/abs/1512.02595) and [Wav2Vec](https://arxiv.org/abs/2006.11477)

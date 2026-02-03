# Quran Recitation Tajwid & Mahraj Evaluation System

An AI-powered system for evaluating Quran recitation accuracy using a **PyTorch CNN+BiLSTM deep learning model**. Analyzes Tajwid rules, Makhraj (articulation points), Madd duration, and Waqf (stopping) correctness.

## Tech Stack

**Backend:**
- Python FastAPI
- **PyTorch** (CNN+BiLSTM model with 3.7M parameters)
- librosa (audio processing)
- soundfile, pydub
- Pydantic (data validation)

**Frontend:**
- React Vite + TypeScript
- Tailwind CSS
- WebAudio API

**ML Model:**
- CNN frontend for spectrogram processing
- Bidirectional LSTM for temporal modeling
- Multi-task learning (phoneme, tajweed, makhraj)
- Attention mechanism for focus

## Features

- 🤖 **Real ML Model**: Uses trained PyTorch CNN+BiLSTM model for analysis
- 🎤 **Audio Recording**: Record recitation directly in the browser
- 📊 **Detailed Scoring**: Get scores for 5 categories:
  - Phoneme Accuracy (32 Arabic letters)
  - Makhraj (5 articulation points)
  - Tajweed Rules (11 rules: ghunnah, madd, qalqalah, ikhfa, idgham, etc.)
  - Madd Duration
  - Waqf (Stops)
- 📝 **Per-Letter Analysis**: View detailed breakdown for each letter
- 🎨 **Visual Feedback**: Color-coded tajweed rules and score visualization

## Project Structure

```
read-quran-score/
├── backend/                  # Python FastAPI backend
│   ├── app/
│   │   ├── api/             # API routes
│   │   ├── core/            # Config
│   │   ├── ml/              # PyTorch ML model
│   │   │   ├── models.py    # CNN+BiLSTM architecture
│   │   │   ├── dataset.py   # Dataset loader
│   │   │   ├── trainer.py   # Training pipeline
│   │   │   └── train.py     # Training script
│   │   ├── models/          # Data models
│   │   ├── services/        # Business logic
│   │   │   ├── audio_processor.py
│   │   │   ├── tajweed_evaluator.py
│   │   │   ├── model_inference.py
│   │   │   └── reference_loader.py
│   │   └── main.py
│   ├── data/                # Reference data
│   │   ├── surahs.json
│   │   ├── tajweed_rules.json
│   │   └── makhraj_map.json
│   ├── checkpoints/         # Trained models
│   │   └── best.pt
│   └── requirements.txt
│
└── frontend/                 # React frontend
    ├── src/
    │   ├── components/
    │   │   ├── AudioRecorder.tsx
    │   │   ├── AyahDisplay.tsx
    │   │   └── Results.tsx
    │   ├── services/
    │   │   └── api.ts
    │   └── App.tsx
    └── package.json
```

## Setup Instructions

### Backend Setup

1. **Install Python dependencies:**

```bash
cd backend
pip install -r requirements.txt
```

Required packages:
- fastapi
- uvicorn[standard]
- **torch torchvision torchaudio** (PyTorch)
- librosa
- pydub
- soundfile
- numpy
- pydantic
- python-multipart

2. **Start the backend server:**

```bash
uvicorn app.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`

3. **Verify backend is running:**

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "service": "quran-evaluation-api",
  "surahs_available": 1
}
```

### Frontend Setup

1. **Install Node.js dependencies:**

```bash
cd frontend
npm install
```

2. **Start the development server:**

```bash
npm run dev
```

The app will be available at `http://localhost:5173`

## Usage

### Basic Workflow

1. **Open the web app** at `http://localhost:5173`
2. **Select an ayah** from Surah Al-Fatiha (7 ayahs available)
3. **Record your recitation**:
   - Click "Record" button
   - Recite the selected ayah
   - Click "Stop" when finished
4. **Review your recording** using the built-in audio player
5. **Click "Evaluate Recitation"** to analyze
6. **View detailed results**:
   - Overall score (0-100)
   - Category breakdowns
   - Per-letter analysis with issues

### API Endpoints

#### Evaluate Recitation
```bash
curl -X POST http://localhost:8000/api/evaluate \
  -F "audio=@recording.wav" \
  -F "surah=1" \
  -F "ayah=1"
```

Response:
```json
{
  "ayah": "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
  "surah": 1,
  "ayah_num": 1,
  "final_score": 87.5,
  "breakdown": {
    "letter_accuracy": 0.95,
    "mahraj": 0.90,
    "tajweed": 0.82,
    "madd": 0.75,
    "waqf": 1.0
  },
  "letters": [...],
  "audio_duration": 5.2
}
```

#### Get Surah Data
```bash
curl http://localhost:8000/api/surah/1
```

#### List Surahs
```bash
curl http://localhost:8000/api/surah
```

## Testing

### Manual Testing

1. **Test Audio Recording**:
   - Open app in browser
   - Grant microphone permissions
   - Record a short test clip
   - Verify playback works

2. **Test Evaluation**:
   - Select Ayah 1:1
   - Record recitation of Al-Fatiha
   - Submit for evaluation
   - Verify results display correctly

3. **Test Error Handling**:
   - Try to evaluate without recording (should show error)
   - Disconnect backend and try evaluation (should show connection error)

### Automated Testing (API)

```bash
# Health check
curl http://localhost:8000/health

# List surahs
curl http://localhost:8000/api/surah

# Get surah details
curl http://localhost:8000/api/surah/1

# Evaluate with sample audio
curl -X POST http://localhost:8000/api/evaluate \
  -F "audio=@test_recording.wav" \
  -F "surah=1" \
  -F "ayah=1"
```

## Implementation Notes

### ML-Based Evaluation

The system now uses a **real PyTorch CNN+BiLSTM model** for evaluation:

- **Model Architecture**:
  - CNN frontend (4 conv blocks) for spectrogram processing
  - Bidirectional LSTM (2 layers) for temporal modeling
  - Self-attention mechanism for focus
  - Multi-task heads for phoneme, tajweed, and makhraj classification
- **Phoneme Detection**: Recognizes 32 Arabic letters from audio
- **Tajweed Rules**: Detects 11 rules (ghunnah, madd, qalqalah, ikhfa, idgham, etc.)
- **Makhraj Classification**: 5 articulation points (al-halq, al-lisan, ash-shafatan, al-khayshum, al-jawf)
- **Madd Duration**: Measures vowel duration against expected ranges
- **Waqf**: Silence detection at appropriate positions

### Current Status

- ✅ **ML Model**: PyTorch CNN+BiLSTM with 3.7M parameters
- ✅ **Training Pipeline**: Full training script with checkpointing
- ✅ **Model Inference**: Load trained models for evaluation
- ⚠️ **Training Data**: Currently using placeholder labels (needs real annotations)
- ⚠️ **Single Surah**: Only includes Al-Fatiha (7 ayahs)

### Future Improvements

1. **Real Training Data**: Add phoneme/tajweed annotations to dataset
2. **Full Quran Coverage**: Add all 114 surahs from Tanzil database
3. **Real-Time Feedback**: Provide per-letter feedback as user recites
4. **Teacher Mode**: Allow teachers to calibrate scores for their students
5. **Mobile Apps**: Native iOS and Android applications (ONNX export)
6. **Cloud Deployment**: Deploy to AWS/GCP with GPU for ML inference

## Reference Data

### Tajweed Rules
Source: Based on cpfair/quran-tajweed annotations

### Makhraj Mapping
Based on 5 main articulation points:
- Al-Halq (Throat) - 6 letters
- Al-Lisaan (Tongue) - 16 letters
- Ash-Shafatan (Lips) - 4 letters
- Al-Khayshum (Nasal) - 2 letters
- Al-Jawf (Chest) - 3 letters

### Surah Text
From Tanzil Quran XML database

## Troubleshooting

### Backend Issues

**Problem**: `ModuleNotFoundError: No module named 'librosa'`

**Solution**:
```bash
pip install librosa
```

**Problem**: Audio file not processing

**Solution**: Ensure audio is in WAV or MP3 format, not corrupted

### Frontend Issues

**Problem**: Microphone not working

**Solution**: Check browser permissions and ensure using HTTPS or localhost

**Problem**: API connection refused

**Solution**: Ensure backend is running on port 8000

## Contributing

This is a research/educational prototype. Contributions welcome for:
- ML model implementation
- Additional tajweed rules
- More surahs
- UI/UX improvements
- Bug fixes

## License

Educational/Research use only.

## Acknowledgments

- Tanzil Project for Quran text database
- cpfair/quran-tajweed for tajweed annotations
- Quranic Arabic corpus for linguistic resources

---

**Version**: 1.0.0 (PyTorch ML)
**Status**: Working with Real ML Model - Al-Fatiha Demo
**Last Updated**: 2025
**Model**: CNN+BiLSTM (3.7M parameters)

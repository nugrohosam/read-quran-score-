
# CLAUDE.md
## Quran Recitation Tajwid & Mahraj Evaluation System

This document defines the **complete technical and conceptual specification**
for a Quran recitation evaluation system focused on **Tajwid, Mahraj, Madd,
and Waqf correctness**, with **no autocorrection**.

The system is designed for **short ayah evaluation**, near real-time feedback,
and teacher-grade scoring.

---

## 1. SYSTEM GOALS

- Evaluate Quran recitation accuracy
- Preserve exact pronunciation (no rewriting text)
- Detect:
  - Phoneme correctness
  - Mahraj (articulation point)
  - Tajwid rules
  - Madd duration
  - Waqf (stop) correctness
- Provide explainable, per-letter scoring

NOT goals:
- Speech-to-text transcription
- Automatic correction or rewriting Quran text

---

## 2. HIGH-LEVEL ARCHITECTURE

Audio → Features → Tajwid Model → Alignment → Scoring → Output

---

## 3. TECH STACK PER STEP

### 3.1 Reference Data (Static)

Purpose: Ground truth Quran structure

Tech:
- Tanzil Quran XML / JSON
- Quranic Tajwid rule tables
- SQLite / JSON storage

Output:
- Per-ayah letter breakdown
- Expected phonemes
- Expected Tajwid rules
- Expected Mahraj

---

### 3.2 Audio Capture

Purpose: High-fidelity input

Tech:
- Web: WebAudio API
- Mobile: Native Audio APIs
- Backend: PortAudio / sounddevice

Format:
- WAV
- 16-bit
- 44.1kHz
- Mono

Output:
- Raw audio chunks (200–500 ms)

---

### 3.3 Audio Preprocessing

Purpose: Normalize input, detect silence

Tech:
- Python: pydub, librosa
- Edge: sox, RNNoise

Steps:
- Noise reduction
- Volume normalization
- Silence detection

Output:
- Cleaned audio
- Energy profile
- Silence mask

---

### 3.4 Feature Extraction

Purpose: Convert audio to analyzable data

Tech:
- librosa
- kaldi
- Praat (optional)

Features:
- MFCC
- Spectrogram
- Formants (F1, F2, F3)
- Duration metrics

Output:
- Numerical feature tensors

---

### 3.5 Tajwid & Phoneme Detection Model

Purpose: Detect how the recitation was pronounced

Model:
- CNN + BiLSTM (recommended)
- Conformer (advanced)

Framework:
- PyTorch
- ONNX for deployment

Input:
- Audio feature tensors

Output:
- Detected phoneme
- Mahraj classification
- Tajwid rule flags
- Madd duration

---

### 3.6 Alignment Engine

Purpose: Match detected phonemes to Quran text

Tech:
- CTC alignment
- Dynamic Time Warping (DTW)

Input:
- Expected letter sequence
- Detected phoneme sequence

Output:
- Per-letter alignment
- Expected vs actual comparison

---

### 3.7 Scoring Engine

Purpose: Generate explainable evaluation scores

Tech:
- Rule-based logic
- Weighted scoring

Scores:
- Letter accuracy
- Mahraj accuracy
- Tajwid rule accuracy
- Madd duration accuracy
- Waqf correctness

---

## 4. SCORING SYSTEM

### 4.1 Letter Accuracy
Correct phoneme vs expected phoneme

### 4.2 Mahraj Score
Exact match, close-group, or incorrect

### 4.3 Tajwid Rule Score
Rule-by-rule correctness:
- Idgham
- Ikhfa
- Qalqalah
- Ghunnah
- Iqlab

### 4.4 Madd Duration Score
Deviation from expected duration

### 4.5 Waqf Score
Silence placement vs allowed stops

---

## 5. OUTPUT FORMAT

### JSON Output Example

```json
{
  "ayah": "بسم الله الرحمن الرحيم",
  "final_score": 87,
  "breakdown": {
    "letter_accuracy": 95,
    "mahraj": 90,
    "tajwid": 82,
    "madd": 75,
    "waqf": 100
  },
  "letters": [
    {
      "char": "ر",
      "expected": {
        "mahraj": "lisan",
        "tajwid": "tarqiq"
      },
      "actual": {
        "mahraj": "lisan",
        "tajwid": "tafkheem"
      },
      "score": 0.6
    }
  ]
}
```

---

## 6. PERFORMANCE TARGETS

Short ayah (<10 seconds):

- Total processing time: < 1 second
- Near real-time feedback achievable

---

## 7. DEPLOYMENT OPTIONS

- Backend server (CPU or GPU)
- Edge device (ONNX)
- Mobile apps
- Classroom teaching tools

---

## 8. ETHICAL & RELIGIOUS CONSIDERATIONS

- No modification of Quran text
- Evaluation-only system
- Designed to assist, not replace, teachers
- Transparent and explainable scoring

---

## 9. FUTURE EXTENSIONS

- Real-time per-letter feedback UI
- Teacher calibration mode
- Multi-qari reference profiles
- Personalized learning curves

---

END OF DOCUMENT

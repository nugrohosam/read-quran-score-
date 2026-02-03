"""
Simple dataset preparation - just copy files and create basic metadata
"""

import json
from pathlib import Path
import librosa
import numpy as np
from tqdm import tqdm

def prepare_simple_dataset(
    source_audio_dir: str,
    output_dir: str,
    max_files: int = 100
):
    """
    Simple dataset preparation - copy audio files and create basic metadata.

    Args:
        source_audio_dir: Path to WAV files (with spaces in name)
        output_dir: Where to save prepared dataset
        max_files: Maximum number of files to process (for testing)
    """
    source_dir = Path(source_audio_dir)
    output_dir = Path(output_dir)

    # Create output structure
    (output_dir / 'audio').mkdir(parents=True, exist_ok=True)
    (output_dir / 'labels').mkdir(exist_ok=True)

    # Find all WAV files
    audio_files = list(source_dir.glob('*.wav'))

    print(f"Found {len(audio_files)} audio files")

    # Limit files for testing
    if max_files and len(audio_files) > max_files:
        audio_files = audio_files[:max_files]
        print(f"Processing first {max_files} files")

    # Process files
    metadata = []

    for idx, audio_file in enumerate(tqdm(audio_files, desc="Processing audio")):
        try:
            # Load audio to verify it works
            audio, sr = librosa.load(str(audio_file), sr=16000, duration=30.0)

            # Standardize filename
            new_name = f"recitation_{idx:04d}.wav"
            new_path = output_dir / 'audio' / new_name

            # Copy file
            import shutil
            import soundfile as sf
            sf.write(str(new_path), audio, sr)

            # Create metadata entry
            metadata.append({
                'audio_file': str(new_path),
                'original_file': audio_file.name,
                'duration': len(audio) / sr,
                'sample_rate': sr,
                'split': 'train' if idx < int(len(audio_files) * 0.8) else 'val'
            })

        except Exception as e:
            print(f"Error processing {audio_file.name}: {e}")
            continue

    # Save metadata
    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✅ Prepared {len(metadata)} files")
    print(f"Train: {sum(1 for m in metadata if m['split'] == 'train')}")
    print(f"Val: {sum(1 for m in metadata if m['split'] == 'val')}")
    print(f"\nDataset saved to: {output_dir}")
    print(f"\n⚠️  Note: This is basic metadata.")
    print(f"   For full training, you need to add phoneme, tajweed, and makhraj labels.")


if __name__ == '__main__':
    import sys

    source = "data/quran-dataset/FINAL SOUND/FINAL SOUND"
    output = "data/quran_dataset"

    # You can adjust max_files (None = all files, 100 = testing)
    max_files = 100  # Start with 100 for testing

    prepare_simple_dataset(source, output, max_files)

    print(f"\n✅ Ready to train!")
    print(f"Run: python -m app.ml.train --data_dir {output} --epochs 50")

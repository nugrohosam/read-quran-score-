"""
Prepare Kaggle Quran Recitation dataset for training.

Converts the CSV + WAV files into the format expected by the dataset loader.
"""

import pandas as pd
import json
from pathlib import Path
import shutil
import librosa
import numpy as np
from typing import Dict, List, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def prepare_quran_dataset(
    csv_path: str,
    audio_dir: str,
    output_dir: str
):
    """
    Prepare Quran dataset for training.

    Args:
        csv_path: Path to QDAT_Quran Recitation.csv
        audio_dir: Path to FINAL SOUND/FINAL SOUND/ directory with WAV files
        output_dir: Where to save prepared dataset
    """
    csv_path = Path(csv_path)
    audio_dir = Path(audio_dir)
    output_dir = Path(output_dir)

    # Create output structure
    (output_dir / 'audio').mkdir(parents=True, exist_ok=True)
    (output_dir / 'labels').mkdir(exist_ok=True)

    # Load CSV
    logger.info(f"Loading CSV from {csv_path}")
    df = pd.read_csv(csv_path)

    logger.info(f"Found {len(df)} rows in CSV")

    # Process each row
    metadata = []
    processed = 0

    for idx, row in df.iterrows():
        # Get audio file ID
        file_id = row.get('Separate tide')
        if pd.isna(file_id):
            continue

        # Audio file path
        audio_file = audio_dir / f"{file_id}.wav"

        if not audio_file.exists():
            logger.warning(f"Audio file not found: {audio_file}")
            continue

        # Copy audio file with standardized name
        new_audio_name = f"recitation_{processed:04d}.wav"
        new_audio_path = output_dir / 'audio' / new_audio_name

        try:
            # Verify audio can be loaded
            audio, sr = librosa.load(str(audio_file), sr=16000, duration=30.0)

            # Save as standardized format
            import soundfile as sf
            sf.write(str(new_audio_path), audio, sr)

            # Extract labels from CSV
            # The CSV has columns for tajweed evaluation scores
            # "The tight noon" = noon/meem rules (ghunnah, etc.)
            # "Concealment" = ikhfa rules
            # "Target" = target letter

            tajweed_labels = []

            # Parse tajweed labels from the numeric columns
            # These appear to be binary indicators (0 or 1)
            tight_noon = row.get('The tight noon', 0)
            concealment = row.get('Concealment', 0)

            if tight_noon == 1:
                tajweed_labels.append('ghunnah')
            if concealment == 1:
                tajweed_labels.append('ikhfa')

            # Get Arabic text if available
            arabic_text = row.get('title', '')

            # Create metadata entry
            entry = {
                'audio_file': str(new_audio_path),
                'original_file': file_id,
                'arabic_text': arabic_text,
                'tajweed_labels': tajweed_labels,
                'age': row.get('Age', -1),
                'gender': row.get('Gender', -1),
                'split': 'train' if processed < int(len(df) * 0.8) else 'val'
            }

            metadata.append(entry)
            processed += 1

            if processed % 100 == 0:
                logger.info(f"Processed {processed} files...")

        except Exception as e:
            logger.error(f"Error processing {file_id}: {e}")
            continue

    # Save metadata
    logger.info(f"Saving metadata for {processed} files")

    with open(output_dir / 'metadata.json', 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info(f"Dataset prepared successfully at {output_dir}")
    logger.info(f"Total samples: {processed}")
    logger.info(f"Train samples: {sum(1 for m in metadata if m['split'] == 'train')}")
    logger.info(f"Val samples: {sum(1 for m in metadata if m['split'] == 'val')}")

    # Create a simple phoneme label file (placeholder for now)
    # In production, you would need detailed phoneme-level annotations
    logger.info("Note: Phoneme-level labels are placeholders.")
    logger.info("For full training, you'll need to annotate phonemes, tajweed rules, and makhraj for each audio file.")


def create_label_templates(output_dir: str):
    """
    Create template label files for manual annotation.
    """
    output_dir = Path(output_dir)
    labels_dir = output_dir / 'labels'

    # Load metadata
    with open(output_dir / 'metadata.json', 'r') as f:
        metadata = json.load(f)

    logger.info("Creating label templates...")

    for entry in metadata:
        audio_name = Path(entry['audio_file']).stem
        label_file = labels_dir / f"{audio_name}.json"

        # Create template
        template = {
            "audio_file": entry['audio_file'],
            "arabic_text": entry['arabic_text'],
            "phonemes": [],  # To be filled: [{"start_time": 0.0, "end_time": 0.15, "label_id": 1, "label": "ب"}]
            "tajweed": [],  # To be filled: [{"start_time": 0.0, "end_time": 0.3, "label_id": 1, "label": "ghunnah"}]
            "makhraj": [],  # To be filled: [{"start_time": 0.0, "end_time": 0.3, "label_id": 2, "label": "shafatan"}]
            "instructions": {
                "phoneme_label_ids": "ا=0, ب=1, ت=2, ث=3, ج=4, ح=5, خ=6, د=7, ذ=8, ر=9, ز=10, س=11, ش=12, ص=13, ض=14, ط=15, ظ=16, ع=17, غ=18, ف=19, ق=20, ك=21, ل=22, م=23, ن=24, ه=25, و=26, ي=27",
                "tajweed_label_ids": "none=0, ghunnah=1, madd_asli=2, madd_wajib=3, madd_jaiz=4, qalqalah=5, ikhfa=6, idgham=7, iqlab=8, tafkheem=9, tarqiq=10",
                "makhraj_label_ids": "al_halq=0, al_lisan=1, ash_shafatan=2, al_khayshum=3, al_jawf=4"
            }
        }

        with open(label_file, 'w', encoding='utf-8') as f:
            json.dump(template, f, ensure_ascii=False, indent=2)

    logger.info(f"Created {len(metadata)} label templates in {labels_dir}")
    logger.info("You can now edit these files to add phoneme, tajweed, and makhraj annotations.")


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 3:
        print("Usage: python -m app.ml.prepare_dataset <csv_path> <audio_dir> [output_dir]")
        print("\nExample:")
        print("  python -m app.ml.prepare_dataset \\")
        print("    data/quran-dataset/QDAT\\ Quran\\ Recitation.csv \\")
        print("    data/quran-dataset/FINAL\\ SOUND/FINAL\\ SOUND \\")
        print("    data/quran_dataset")
        sys.exit(1)

    csv_path = sys.argv[1]
    audio_dir = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else 'data/quran_dataset'

    prepare_quran_dataset(csv_path, audio_dir, output_dir)

    # Create label templates
    create_label_templates(output_dir)

    print("\n✅ Dataset prepared!")
    print(f"\nNext steps:")
    print(f"1. Review metadata.json to see the dataset structure")
    print(f"2. Annotate phonemes/tajweed/makhraj in the label files")
    print(f"3. Run training: python -m app.ml.train --data_dir {output_dir} --epochs 50")

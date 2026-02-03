"""
Create label file templates for manual annotation.

This script generates template JSON files for each audio file,
populating them with the Arabic text from reference data.
"""

import json
from pathlib import Path
from app.services.reference_loader import reference_loader

# Arabic letter to phoneme ID mapping
PHONEME_MAP = {
    'ا': 0, 'ب': 1, 'ت': 2, 'ث': 3, 'ج': 4, 'ح': 5, 'خ': 6, 'د': 7, 'ذ': 8,
    'ر': 9, 'ز': 10, 'س': 11, 'ش': 12, 'ص': 13, 'ض': 14, 'ط': 15, 'ظ': 16,
    'ع': 17, 'غ': 18, 'ف': 19, 'ق': 20, 'ك': 21, 'ل': 22, 'م': 23, 'ن': 24,
    'ه': 25, 'و': 26, 'ي': 27, 'ء': 28, 'أ': 29, 'إ': 30, 'آ': 31
}

# Reverse map for display
ID_TO_PHONEME = {v: k for k, v in PHONEME_MAP.items()}

def create_label_template(metadata_entry, output_dir: Path) -> None:
    """
    Create a label template for a single audio file.

    For simplicity, we'll assign Surah Al-Fatiha (1:1) as the default text.
    You can edit the JSON file to change the ayah.
    """
    audio_path = Path(metadata_entry['audio_file'])
    audio_stem = audio_path.stem  # e.g., "recitation_0000"

    # Get reference text for Surah Al-Fatiha 1:1 (Bismillah)
    # You can change this to any ayah
    surah_id = 1
    ayah_num = 1
    ayah_info = reference_loader.get_ayah(surah_id, ayah_num)

    if not ayah_info:
        print(f"Warning: Could not find ayah {surah_id}:{ayah_num}")
        return

    # Extract letters from ayah
    letters_data = []
    current_time = 0.0

    # Estimate time per letter (based on audio duration)
    audio_duration = metadata_entry.get('duration', 10.0)
    valid_letters = [l for l in ayah_info.letters if l.makhraj is not None]
    time_per_letter = audio_duration / len(valid_letters) if valid_letters else 0.2

    for letter_info in ayah_info.letters:
        if letter_info.makhraj is None:
            continue  # Skip diacritics

        # Get phoneme ID
        char = letter_info.char
        phoneme_id = PHONEME_MAP.get(char, 0)  # Default to alif if not found

        # Create time segment
        start_time = current_time
        end_time = current_time + time_per_letter
        current_time = end_time

        letters_data.append({
            "char": char,
            "index": letter_info.index,
            "start_time": round(start_time, 3),
            "end_time": round(end_time, 3),
            "phoneme_id": phoneme_id,
            "phoneme": char,
            "expected_makhraj": letter_info.makhraj,
            "expected_tajweed": letter_info.tajweed if letter_info.tajweed else ["none"]
        })

    # Create template
    template = {
        "audio_file": str(audio_path),
        "original_file": metadata_entry.get('original_file', ''),
        "surah": surah_id,
        "ayah": ayah_num,
        "arabic_text": ayah_info.text,
        "duration": audio_duration,
        "instructions": {
            "step_1": "Listen to the audio and verify it matches the Arabic text above",
            "step_2": "Adjust start_time and end_time for each letter if needed",
            "step_3": "Verify phoneme_id matches the pronounced letter (use PHONEME_MAP below)",
            "step_4": "Optional: Add tajweed and makhraj labels for detailed analysis"
        },
        "phoneme_map": PHONEME_MAP,
        "letters": letters_data
    }

    # Save template
    output_file = output_dir / f"{audio_stem}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(template, f, ensure_ascii=False, indent=2)

    print(f"✓ Created: {output_file}")

def main():
    """Create label templates for all audio files."""

    # Paths
    data_dir = Path('data/quran_dataset')
    metadata_file = data_dir / 'metadata.json'
    labels_dir = data_dir / 'labels'

    # Create labels directory
    labels_dir.mkdir(exist_ok=True)

    # Load metadata
    print(f"Loading metadata from {metadata_file}...")
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)

    print(f"Found {len(metadata)} audio files")
    print(f"Creating label templates in {labels_dir}...")
    print()

    # Process first 10 files only (for testing)
    # You can change this number or process all files
    num_files_to_process = min(10, len(metadata))

    for i, entry in enumerate(metadata[:num_files_to_process]):
        create_label_template(entry, labels_dir)

    print()
    print(f"✅ Created {num_files_to_process} label templates!")
    print()
    print("Next steps:")
    print("1. Open the JSON files in data/quran_dataset/labels/")
    print("2. Listen to each audio file")
    print("3. Adjust the timing and labels if needed")
    print("4. Run training: python -m app.ml.train --data_dir data/quran_dataset --epochs 30")
    print()
    print("Note: Currently using Surah Al-Fatiha 1:1 for all files.")
    print("You can edit the 'surah' and 'ayah' fields in each JSON to match the actual recitation.")

if __name__ == '__main__':
    main()

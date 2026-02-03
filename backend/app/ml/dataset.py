"""
Dataset loader for Quran Recitation Kaggle Dataset
https://www.kaggle.com/datasets/annealdahi/quran-recitation

Handles audio loading, preprocessing, and label generation for training.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')


class QuranRecitationDataset(Dataset):
    """
    PyTorch Dataset for Quran Recitation audio.

    Expected dataset structure:
    data/
    ├── audio/
    │   ├── surah_ayah_001.mp3
    │   ├── surah_ayah_002.mp3
    │   └── ...
    ├── labels/
    │   ├── annotations.json  # Tajweed labels
    │   └── phonemes.json     # Phoneme alignments
    └── metadata.json
    """

    def __init__(
        self,
        data_dir: str,
        sample_rate: int = 16000,
        n_mels: int = 128,
        n_fft: int = 2048,
        hop_length: int = 512,
        max_duration: float = 30.0,
        split: str = 'train',
        augment: bool = False
    ):
        """
        Args:
            data_dir: Root directory of dataset
            sample_rate: Audio sample rate
            n_mels: Number of mel bins for spectrogram
            n_fft: FFT size
            hop_length: Hop length for STFT
            max_duration: Maximum audio duration in seconds
            split: 'train', 'val', or 'test'
            augment: Whether to apply data augmentation
        """
        self.data_dir = Path(data_dir)
        self.audio_dir = self.data_dir / 'audio'
        self.labels_dir = self.data_dir / 'labels'

        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.max_duration = max_duration
        self.augment = augment and (split == 'train')

        # Load metadata
        self.metadata = self._load_metadata()

        # Filter by split
        self.samples = [m for m in self.metadata if m.get('split', 'train') == split]

        print(f"Loaded {len(self.samples)} samples for {split} split")

    def _load_metadata(self) -> List[Dict[str, Any]]:
        """Load dataset metadata."""
        metadata_file = self.data_dir / 'metadata.json'

        if metadata_file.exists():
            with open(metadata_file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            return metadata
        else:
            # Auto-generate from audio files
            return self._generate_metadata()

    def _generate_metadata(self) -> List[Dict[str, Any]]:
        """Generate metadata from audio files if not provided."""
        metadata = []

        if not self.audio_dir.exists():
            print(f"Warning: Audio directory not found: {self.audio_dir}")
            return metadata

        # Get all audio files
        audio_files = list(self.audio_dir.glob('*.mp3')) + \
                      list(self.audio_dir.glob('*.wav'))

        for audio_file in audio_files:
            # Parse filename (e.g., "surah_ayah_001.mp3")
            parts = audio_file.stem.split('_')
            if len(parts) >= 2:
                surah = int(parts[0].replace('surah', ''))
                ayah = int(parts[1].replace('ayah', ''))

                metadata.append({
                    'audio_file': str(audio_file),
                    'surah': surah,
                    'ayah': ayah,
                    'split': 'train'  # Default to train
                })

        return metadata

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Load and preprocess a single sample.

        Returns:
            Dictionary with:
                - spectrogram: (channels, freq, time)
                - phonemes: (time,) - phoneme labels
                - tajweed: (time,) - tajweed labels
                - makhraj: (time,) - makhraj labels
                - mask: (time,) - valid mask
                - metadata: dict
        """
        sample = self.samples[idx]

        # Load audio
        audio_path = sample['audio_file']
        audio, sr = librosa.load(audio_path, sr=self.sample_rate)

        # Truncate or pad to max duration
        max_samples = int(self.max_duration * self.sample_rate)
        if len(audio) > max_samples:
            audio = audio[:max_samples]
        elif len(audio) < max_samples:
            padding = max_samples - len(audio)
            audio = np.pad(audio, (0, padding))

        # Data augmentation
        if self.augment:
            audio = self._augment_audio(audio)

        # Compute mel spectrogram
        spectrogram = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )

        # Convert to log scale
        spectrogram = librosa.power_to_db(spectrogram, ref=np.max)

        # Normalize
        spectrogram = (spectrogram - spectrogram.mean()) / (spectrogram.std() + 1e-8)

        # Convert to log scale
        spectrogram = librosa.power_to_db(spectrogram, ref=np.max)

        # Normalize
        spectrogram = (spectrogram - spectrogram.mean()) / (spectrogram.std() + 1e-8)

        # Get actual time steps (no padding!)
        time_steps = spectrogram.shape[1]

        # Generate labels
        labels = self._load_labels(sample, time_steps, time_steps)

        # Convert to tensor
        spectrogram = torch.FloatTensor(spectrogram).unsqueeze(0)  # Add channel dim

        return {
            'spectrogram': spectrogram,
            'phonemes': torch.LongTensor(labels['phonemes']),
            'tajweed': torch.LongTensor(labels['tajweed']),
            'makhraj': torch.LongTensor(labels['makhraj']),
            'mask': torch.BoolTensor(labels['mask']),
            'metadata': sample
        }

    def _augment_audio(self, audio: np.ndarray) -> np.ndarray:
        """Apply data augmentation to audio."""
        # Time stretching
        if np.random.rand() < 0.3:
            rate = np.random.uniform(0.9, 1.1)
            audio = librosa.effects.time_stretch(y=audio, rate=rate)

        # Pitch shifting
        if np.random.rand() < 0.3:
            n_steps = np.random.uniform(-2, 2)
            audio = librosa.effects.pitch_shift(y=audio, sr=self.sample_rate, n_steps=n_steps)

        # Add noise
        if np.random.rand() < 0.3:
            noise = np.random.randn(len(audio)) * 0.001
            audio = audio + noise

        return audio

    def _load_labels(self, sample: Dict, padded_time_steps: int, actual_time_steps: int) -> Dict[str, np.ndarray]:
        """
        Load labels for a sample.

        Args:
            sample: Sample metadata
            padded_time_steps: Total time steps after padding
            actual_time_steps: Actual audio time steps (before padding)

        If labels file doesn't exist, generates placeholder labels.
        """
        # Try to load label file based on audio filename
        audio_path = Path(sample['audio_file'])
        audio_stem = audio_path.stem  # e.g., "recitation_0000"
        label_file = self.labels_dir / f"{audio_stem}.json"

        if label_file.exists():
            with open(label_file, 'r', encoding='utf-8') as f:
                label_data = json.load(f)

            # Extract letters data
            letters = label_data.get('letters', [])

            # Convert to label format expected by _align_labels
            phoneme_labels = []
            tajweed_labels = []
            makhraj_labels = []

            # Makhraj name to ID mapping
            makhraj_name_to_id = {
                'al_halq': 0,
                'al_lisan': 1,
                'ash_shafatan': 2,
                'al_khayshum': 3,
                'al_jawf': 4
            }

            for letter in letters:
                # Phoneme label
                phoneme_labels.append({
                    'start_time': letter['start_time'],
                    'end_time': letter['end_time'],
                    'label_id': letter['phoneme_id']
                })

                # Tajweed label (use first tajweed rule if available)
                tajweed_rules = letter.get('expected_tajweed', ['none'])
                tajweed_name = tajweed_rules[0] if tajweed_rules else 'none'

                # Tajweed name to ID
                tajweed_map = {
                    'none': 0, 'ghunnah': 1, 'madd_asli': 2, 'madd_wajib': 3,
                    'madd_jaiz': 4, 'qalqalah': 5, 'ikhfa': 6, 'idgham': 7,
                    'iqlab': 8, 'tafkheem': 9, 'tarqiq': 10
                }
                tajweed_id = tajweed_map.get(tajweed_name, 0)

                tajweed_labels.append({
                    'start_time': letter['start_time'],
                    'end_time': letter['end_time'],
                    'label_id': tajweed_id
                })

                # Makhraj label
                makhraj_name = letter.get('expected_makhraj', 'al_lisan')
                makhraj_id = makhraj_name_to_id.get(makhraj_name, 1)

                makhraj_labels.append({
                    'start_time': letter['start_time'],
                    'end_time': letter['end_time'],
                    'label_id': makhraj_id
                })

            # Align labels to time steps
            phonemes = self._align_labels(phoneme_labels, actual_time_steps)
            tajweed = self._align_labels(tajweed_labels, actual_time_steps)
            makhraj = self._align_labels(makhraj_labels, actual_time_steps)

            # Pad to padded_time_steps
            if actual_time_steps < padded_time_steps:
                pad_size = padded_time_steps - actual_time_steps
                phonemes = np.pad(phonemes, (0, pad_size), constant_values=-1)
                tajweed = np.pad(tajweed, (0, pad_size), constant_values=-1)
                makhraj = np.pad(makhraj, (0, pad_size), constant_values=-1)

            # Create mask: True for actual audio, False for padding
            mask = np.ones(padded_time_steps, dtype=bool)
            mask[actual_time_steps:] = False
        else:
            # Generate placeholder labels (all zeros)
            phonemes = np.zeros(padded_time_steps, dtype=np.int64)
            tajweed = np.zeros(padded_time_steps, dtype=np.int64)
            makhraj = np.zeros(padded_time_steps, dtype=np.int64)

            # Create mask: True for actual audio, False for padding
            mask = np.ones(padded_time_steps, dtype=bool)
            mask[actual_time_steps:] = False

        return {
            'phonemes': phonemes,
            'tajweed': tajweed,
            'makhraj': makhraj,
            'mask': mask
        }

    def _align_labels(self, labels: List[Dict], time_steps: int) -> np.ndarray:
        """
        Align time-aligned labels to spectrogram time steps.
        """
        aligned = np.zeros(time_steps, dtype=np.int64)

        if not labels:
            return aligned

        # Each label has start_time, end_time, label_id
        time_per_step = self.hop_length / self.sample_rate

        for label in labels:
            start_step = int(label['start_time'] / time_per_step)
            end_step = int(label['end_time'] / time_per_step)

            # Clamp to valid range
            start_step = max(0, min(start_step, time_steps - 1))
            end_step = max(0, min(end_step, time_steps))

            # Assign label to time range
            aligned[start_step:end_step] = label['label_id']

        return aligned


def create_dataloaders(
    data_dir: str,
    batch_size: int = 8,
    num_workers: int = 4,
    sample_rate: int = 16000
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    """
    train_dataset = QuranRecitationDataset(
        data_dir,
        split='train',
        augment=True,
        sample_rate=sample_rate
    )

    val_dataset = QuranRecitationDataset(
        data_dir,
        split='val',
        augment=False,
        sample_rate=sample_rate
    )

    test_dataset = QuranRecitationDataset(
        data_dir,
        split='test',
        augment=False,
        sample_rate=sample_rate
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )

    return train_loader, val_loader, test_loader


# Dataset preparation helper
def prepare_kaggle_dataset(
    kaggle_path: str,
    output_path: str,
    train_split: float = 0.8
):
    """
    Prepare Kaggle dataset for training.

    Args:
        kaggle_path: Path to downloaded Kaggle dataset
        output_path: Where to save processed dataset
        train_split: Fraction of data for training
    """
    from pathlib import Path
    import shutil

    kaggle_path = Path(kaggle_path)
    output_path = Path(output_path)

    # Create output structure
    (output_path / 'audio').mkdir(parents=True, exist_ok=True)
    (output_path / 'labels').mkdir(exist_ok=True)

    # Find audio files in Kaggle dataset
    # Adjust this based on actual Kaggle dataset structure
    audio_files = list(kaggle_path.glob('**/*.mp3')) + \
                  list(kaggle_path.glob('**/*.wav'))

    print(f"Found {len(audio_files)} audio files")

    # Copy audio files
    metadata = []

    for i, audio_file in enumerate(audio_files):
        # Determine surah and ayah from filename/path
        # This depends on actual Kaggle dataset structure
        new_name = f"recitation_{i:04d}.mp3"
        shutil.copy(audio_file, output_path / 'audio' / new_name)

        metadata.append({
            'audio_file': str(output_path / 'audio' / new_name),
            'split': 'train' if i < len(audio_files) * train_split else 'val'
        })

    # Save metadata
    with open(output_path / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Dataset prepared at {output_path}")
    print(f"Samples: {len(metadata)}")


if __name__ == '__main__':
    # Test dataset
    data_dir = Path('./data/quran_dataset')

    if data_dir.exists():
        dataset = QuranRecitationDataset(str(data_dir), split='train')

        if len(dataset) > 0:
            sample = dataset[0]
            print(f"Spectrogram shape: {sample['spectrogram'].shape}")
            print(f"Phonemes shape: {sample['phonemes'].shape}")
            print(f"Tajweed shape: {sample['tajweed'].shape}")
            print(f"Makhraj shape: {sample['makhraj'].shape}")
    else:
        print(f"Dataset not found at {data_dir}")
        print("Please download dataset from Kaggle and run prepare_kaggle_dataset()")

def custom_collate_fn(batch):
    """Custom collate to handle variable-length spectrograms"""
    max_time = max([item['spectrogram'].shape[2] for item in batch])
    spectrograms = []
    phonemes = []
    tajweed = []
    makhraj = []
    masks = []
    metadata = []
    for item in batch:
        spec = item['spectrogram']
        time = spec.shape[2]
        if time < max_time:
            pad_size = max_time - time
            spec = torch.nn.functional.pad(spec, (0, pad_size, 0, 0))

        # Pad labels to max_time
        phoneme_label = item['phonemes']
        tajweed_label = item['tajweed']
        makhraj_label = item['makhraj']
        mask_label = item['mask']

        if len(phoneme_label) < max_time:
            pad_size = max_time - len(phoneme_label)
            # Use -1 as padding value for labels (will be masked out)
            phoneme_label = torch.nn.functional.pad(phoneme_label, (0, pad_size), value=-1)
            tajweed_label = torch.nn.functional.pad(tajweed_label, (0, pad_size), value=-1)
            makhraj_label = torch.nn.functional.pad(makhraj_label, (0, pad_size), value=-1)
            mask_label = torch.nn.functional.pad(mask_label, (0, pad_size), value=False)

        phonemes.append(phoneme_label)
        tajweed.append(tajweed_label)
        makhraj.append(makhraj_label)
        masks.append(mask_label)
        metadata.append(item['metadata'])
        spectrograms.append(spec)
    return {
        'spectrogram': torch.stack(spectrograms),
        'phonemes': torch.stack(phonemes),
        'tajweed': torch.stack(tajweed),
        'makhraj': torch.stack(makhraj),
        'mask': torch.stack(masks),
        'metadata': metadata
    }


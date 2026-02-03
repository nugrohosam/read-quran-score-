"""
Test if label files are loading correctly.
"""

from app.ml.dataset import QuranRecitationDataset

# Load dataset
dataset = QuranRecitationDataset(
    'data/quran_dataset',
    split='train',
    augment=False
)

print(f"Dataset size: {len(dataset)}")

if len(dataset) > 0:
    # Load first sample
    sample = dataset[0]

    print("\n=== First Sample ===")
    print(f"Spectrogram shape: {sample['spectrogram'].shape}")
    print(f"Phonemes shape: {sample['phonemes'].shape}")
    print(f"Tajweed shape: {sample['tajweed'].shape}")
    print(f"Makhraj shape: {sample['makhraj'].shape}")
    print(f"Mask shape: {sample['mask'].shape}")

    # Check if labels are zeros or real labels
    phoneme_unique = set(sample['phonemes'].numpy())
    tajweed_unique = set(sample['tajweed'].numpy())
    makhraj_unique = set(sample['makhraj'].numpy())

    print(f"\nUnique phoneme IDs: {sorted(phoneme_unique)}")
    print(f"Unique tajweed IDs: {sorted(tajweed_unique)}")
    print(f"Unique makhraj IDs: {sorted(makhraj_unique)}")

    # Check if we have real labels (not just zeros)
    if len(phoneme_unique) > 1 or 0 not in phoneme_unique:
        print("\n✅ SUCCESS: Real labels detected!")
    else:
        print("\n❌ WARNING: Only placeholder labels (all zeros) detected!")

    # Show first 20 phoneme labels
    print(f"\nFirst 20 phoneme labels: {sample['phonemes'][:20].tolist()}")

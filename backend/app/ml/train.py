"""
Training script for Tajweed/Phoneme Detection Model

Usage:
    python -m app.ml.train --data_dir /path/to/dataset --epochs 50 --batch_size 8
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.ml.models import create_model
from app.ml.dataset import create_dataloaders, QuranRecitationDataset
from app.ml.trainer import Trainer
import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Train Tajweed/Phoneme Detection Model')

    # Data arguments
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to dataset directory')
    parser.add_argument('--sample_rate', type=int, default=16000,
                       help='Audio sample rate')
    parser.add_argument('--max_duration', type=float, default=30.0,
                       help='Maximum audio duration in seconds')

    # Model arguments
    parser.add_argument('--model_size', type=str, default='base',
                       choices=['tiny', 'base', 'large'],
                       help='Model size')
    parser.add_argument('--pretrained', action='store_true',
                       help='Use pretrained weights')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')

    # Checkpointing
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')

    # Device
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')

    # Loss weights
    parser.add_argument('--phoneme_weight', type=float, default=1.0,
                       help='Weight for phoneme loss')
    parser.add_argument('--tajweed_weight', type=float, default=0.5,
                       help='Weight for tajweed loss')
    parser.add_argument('--makhraj_weight', type=float, default=0.3,
                       help='Weight for makhraj loss')

    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    logger.info(f"Using device: {device}")

    # Create model
    logger.info(f"Creating {args.model_size} model...")
    model = create_model(args.model_size, pretrained=args.pretrained)

    if device == 'cuda':
        model = torch.compile(model)  # Optimize for GPU

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create dataloaders
    logger.info(f"Loading dataset from {args.data_dir}...")

    try:
        train_loader, val_loader, _ = create_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            sample_rate=args.sample_rate
        )

        logger.info(f"Train samples: {len(train_loader.dataset)}")
        logger.info(f"Val samples: {len(val_loader.dataset)}")

    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        logger.info("Dataset not found or empty. Please ensure dataset is prepared.")
        logger.info("You may need to download the Kaggle dataset first:")
        logger.info("  https://www.kaggle.com/datasets/annealdahi/quran-recitation")
        return

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoint_dir=args.checkpoint_dir,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        device=device
    )

    # Update loss weights
    trainer.criterion.phoneme_weight = args.phoneme_weight
    trainer.criterion.tajweed_weight = args.tajweed_weight
    trainer.criterion.makhraj_weight = args.makhraj_weight

    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    logger.info(f"Starting training for {args.epochs} epochs...")
    trainer.train(num_epochs=args.epochs)

    logger.info("Training completed!")
    logger.info(f"Best validation loss: {trainer.best_val_loss:.4f}")
    logger.info(f"Model saved to: {args.checkpoint_dir}/best.pt")


if __name__ == '__main__':
    main()

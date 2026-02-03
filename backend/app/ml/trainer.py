"""
Training Pipeline for Tajweed/Phoneme Model

Includes:
- Multi-task loss functions
- Training loop with validation
- Metrics calculation
- Model checkpointing
- Early stopping
- Learning rate scheduling
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import json
from tqdm import tqdm
import logging

from app.ml.models import TajweedPhonemeModel, create_model
from app.ml.dataset import QuranRecitationDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultiTaskLoss(nn.Module):
    """
    Multi-task loss combining phoneme, tajweed, and makhraj losses.
    """

    def __init__(
        self,
        phoneme_weight: float = 1.0,
        tajweed_weight: float = 0.5,
        makhraj_weight: float = 0.3,
        label_smoothing: float = 0.1
    ):
        super().__init__()

        self.phoneme_weight = phoneme_weight
        self.tajweed_weight = tajweed_weight
        self.makhraj_weight = makhraj_weight

        # Cross-entropy with label smoothing
        self.phoneme_criterion = nn.CrossEntropyLoss(
            ignore_index=-1,
            label_smoothing=label_smoothing
        )
        self.tajweed_criterion = nn.CrossEntropyLoss(
            ignore_index=-1,
            label_smoothing=label_smoothing
        )
        self.makhraj_criterion = nn.CrossEntropyLoss(
            ignore_index=-1,
            label_smoothing=label_smoothing
        )

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Calculate weighted multi-task loss.

        Args:
            predictions: Model outputs {'phonemes', 'tajweed', 'makhraj'}
            targets: Ground truth labels
            mask: Valid mask (B, T)

        Returns:
            total_loss, individual_losses
        """
        # Debug output
        # print(f"Predictions phonemes shape: {predictions['phonemes'].shape}")
        # print(f"Mask shape: {mask.shape}")

        # Reshape predictions: (B, T, C) -> (B*T, C)
        B, T, C = predictions['phonemes'].shape

        phoneme_preds = predictions['phonemes'].reshape(-1, C)
        tajweed_preds = predictions['tajweed'].reshape(-1, predictions['tajweed'].size(-1))
        makhraj_preds = predictions['makhraj'].reshape(-1, predictions['makhraj'].size(-1))

        # Reshape targets: (B, T) -> (B*T,)
        phoneme_targets = targets['phonemes'].reshape(-1)
        tajweed_targets = targets['tajweed'].reshape(-1)
        makhraj_targets = targets['makhraj'].reshape(-1)

        # Reshape mask: (B, T) -> (B*T,)
        mask_flat = mask.reshape(-1)

        # Only compute loss for valid positions
        valid_indices = mask_flat

        # Filter to valid positions only
        phoneme_preds_valid = phoneme_preds[valid_indices]
        tajweed_preds_valid = tajweed_preds[valid_indices]
        makhraj_preds_valid = makhraj_preds[valid_indices]

        phoneme_targets_valid = phoneme_targets[valid_indices]
        tajweed_targets_valid = tajweed_targets[valid_indices]
        makhraj_targets_valid = makhraj_targets[valid_indices]

        # Check if we have valid targets
        if phoneme_targets_valid.numel() == 0:
            # No valid targets, return zero loss
            zero_loss = torch.tensor(0.0, device=phoneme_preds.device, requires_grad=True)
            return zero_loss, {
                'total': zero_loss,
                'phoneme': zero_loss,
                'tajweed': zero_loss,
                'makhraj': zero_loss
            }

        # Calculate losses
        phoneme_loss = self.phoneme_criterion(phoneme_preds_valid, phoneme_targets_valid)
        tajweed_loss = self.tajweed_criterion(tajweed_preds_valid, tajweed_targets_valid)
        makhraj_loss = self.makhraj_criterion(makhraj_preds_valid, makhraj_targets_valid)

        # Weighted sum
        total_loss = (
            self.phoneme_weight * phoneme_loss +
            self.tajweed_weight * tajweed_loss +
            self.makhraj_weight * makhraj_loss
        )

        losses = {
            'total': total_loss,
            'phoneme': phoneme_loss,
            'tajweed': tajweed_loss,
            'makhraj': makhraj_loss
        }

        return total_loss, losses


class MetricsTracker:
    """Track and compute metrics during training."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.metrics = {
            'phoneme_correct': 0,
            'phoneme_total': 0,
            'tajweed_correct': 0,
            'tajweed_total': 0,
            'makhraj_correct': 0,
            'makhraj_total': 0
        }

    def update(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        mask: torch.Tensor
    ):
        """Update metrics with batch predictions."""
        # Get predicted classes
        phoneme_preds = torch.argmax(predictions['phonemes'], dim=-1)
        tajweed_preds = torch.argmax(predictions['tajweed'], dim=-1)
        makhraj_preds = torch.argmax(predictions['makhraj'], dim=-1)

        # Apply mask
        phoneme_preds = torch.where(mask, phoneme_preds, torch.tensor(-1, device=mask.device))
        tajweed_preds = torch.where(mask, tajweed_preds, torch.tensor(-1, device=mask.device))
        makhraj_preds = torch.where(mask, makhraj_preds, torch.tensor(-1, device=mask.device))

        # Calculate correct predictions
        self.metrics['phoneme_correct'] += (phoneme_preds == targets['phonemes']).sum().item()
        self.metrics['phoneme_total'] += mask.sum().item()

        self.metrics['tajweed_correct'] += (tajweed_preds == targets['tajweed']).sum().item()
        self.metrics['tajweed_total'] += mask.sum().item()

        self.metrics['makhraj_correct'] += (makhraj_preds == targets['makhraj']).sum().item()
        self.metrics['makhraj_total'] += mask.sum().item()

    def compute(self) -> Dict[str, float]:
        """Compute final metrics."""
        return {
            'phoneme_accuracy': self.metrics['phoneme_correct'] / max(1, self.metrics['phoneme_total']),
            'tajweed_accuracy': self.metrics['tajweed_correct'] / max(1, self.metrics['tajweed_total']),
            'makhraj_accuracy': self.metrics['makhraj_correct'] / max(1, self.metrics['makhraj_total']),
            'overall_accuracy': (
                self.metrics['phoneme_correct'] +
                self.metrics['tajweed_correct'] +
                self.metrics['makhraj_correct']
            ) / max(1, self.metrics['phoneme_total'] + self.metrics['tajweed_total'] + self.metrics['makhraj_total'])
        }


class Trainer:
    """
    Training class for Tajweed/Phoneme model.
    """

    def __init__(
        self,
        model: TajweedPhonemeModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        checkpoint_dir: str = './checkpoints',
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        mixed_precision: bool = True
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.mixed_precision = mixed_precision

        # Loss function
        self.criterion = MultiTaskLoss(
            phoneme_weight=1.0,
            tajweed_weight=0.5,
            makhraj_weight=0.3,
            label_smoothing=0.1
        )

        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=3
        )

        # Grad scaler for mixed precision
        self.scaler = GradScaler() if mixed_precision else None

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.max_patience = 10

        # History
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': []
        }

    def train_epoch(self) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch."""
        self.model.train()
        metrics_tracker = MetricsTracker()
        total_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch in pbar:
            # Move to device
            spectrogram = batch['spectrogram'].to(self.device)
            phonemes = batch['phonemes'].to(self.device)
            tajweed = batch['tajweed'].to(self.device)
            makhraj = batch['makhraj'].to(self.device)
            mask = batch['mask'].to(self.device)

            # Forward pass
            if self.mixed_precision:
                with autocast():
                    predictions = self.model(spectrogram)

                    # Get actual shapes after CNN pooling
                    B, T, C = predictions['phonemes'].shape

                    # Slice mask and targets to match actual output size
                    actual_mask = mask[:, :T]

                    loss, loss_dict = self.criterion(
                        predictions,
                        {'phonemes': phonemes[:, :T], 'tajweed': tajweed[:, :T], 'makhraj': makhraj[:, :T]},
                        actual_mask
                    )
            else:
                predictions = self.model(spectrogram)

                # Get actual shapes after CNN pooling
                B, T, C = predictions['phonemes'].shape

                # Slice mask and targets to match actual output size
                actual_mask = mask[:, :T]

                loss, loss_dict = self.criterion(
                    predictions,
                    {'phonemes': phonemes[:, :T], 'tajweed': tajweed[:, :T], 'makhraj': makhraj[:, :T]},
                    actual_mask
                )

            # Backward pass
            self.optimizer.zero_grad()

            if self.mixed_precision:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            # Update metrics (use sliced targets and mask)
            B, T, C = predictions['phonemes'].shape
            actual_mask = mask[:, :T]

            metrics_tracker.update(
                predictions,
                {'phonemes': phonemes[:, :T], 'tajweed': tajweed[:, :T], 'makhraj': makhraj[:, :T]},
                actual_mask
            )

            total_loss += loss.item()

            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'phon_acc': metrics_tracker.metrics['phoneme_correct'] / max(1, metrics_tracker.metrics['phoneme_total'])
            })

        avg_loss = total_loss / len(self.train_loader)
        metrics = metrics_tracker.compute()

        return avg_loss, metrics

    def validate(self) -> Tuple[float, Dict[str, float]]:
        """Validate the model."""
        self.model.eval()
        metrics_tracker = MetricsTracker()
        total_loss = 0.0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move to device
                spectrogram = batch['spectrogram'].to(self.device)
                phonemes = batch['phonemes'].to(self.device)
                tajweed = batch['tajweed'].to(self.device)
                makhraj = batch['makhraj'].to(self.device)
                mask = batch['mask'].to(self.device)

                # Forward pass
                predictions = self.model(spectrogram)

                # Get actual shapes after CNN pooling
                B, T, C = predictions['phonemes'].shape

                # Slice mask and targets to match actual output size
                actual_mask = mask[:, :T]

                loss, _ = self.criterion(
                    predictions,
                    {'phonemes': phonemes[:, :T], 'tajweed': tajweed[:, :T], 'makhraj': makhraj[:, :T]},
                    actual_mask
                )

                # Update metrics
                metrics_tracker.update(
                    predictions,
                    {'phonemes': phonemes[:, :T], 'tajweed': tajweed[:, :T], 'makhraj': makhraj[:, :T]},
                    actual_mask
                )

                total_loss += loss.item()

        avg_loss = total_loss / len(self.val_loader)
        metrics = metrics_tracker.compute()

        return avg_loss, metrics

    def train(self, num_epochs: int):
        """Full training loop."""
        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Device: {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        for epoch in range(num_epochs):
            self.current_epoch = epoch + 1

            # Train
            train_loss, train_metrics = self.train_epoch()

            # Validate
            val_loss, val_metrics = self.validate()

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_metrics'].append(train_metrics)
            self.history['val_metrics'].append(val_metrics)

            # Learning rate scheduling
            self.scheduler.step(val_loss)

            # Log results
            logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")
            logger.info(f"Train Loss: {train_loss:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f}")
            logger.info(f"Train Phoneme Acc: {train_metrics['phoneme_accuracy']:.4f}")
            logger.info(f"Val Phoneme Acc: {val_metrics['phoneme_accuracy']:.4f}")

            # Save checkpoint
            self.save_checkpoint(epoch, val_loss)

            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                logger.info("✓ New best model!")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.max_patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

        logger.info("Training completed!")

    def save_checkpoint(self, epoch: int, val_loss: float):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'best_val_loss': self.best_val_loss,
            'history': self.history
        }

        # Save latest
        torch.save(checkpoint, self.checkpoint_dir / 'latest.pt')

        # Save best
        if val_loss == self.best_val_loss:
            torch.save(checkpoint, self.checkpoint_dir / 'best.pt')

        # Save every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save(checkpoint, self.checkpoint_dir / f'epoch_{epoch+1}.pt')

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']

        logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")


if __name__ == '__main__':
    # Example usage
    print("Training script ready!")
    print("To train, run:")
    print("  python -m app.ml.train --data_dir /path/to/dataset --epochs 50")

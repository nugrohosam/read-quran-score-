"""
PyTorch CNN + BiLSTM Model for Quranic Tajweed and Phoneme Detection

Architecture:
1. CNN layers: Extract local patterns from spectrograms
2. BiLSTM: Capture temporal dependencies in recitation
3. Attention: Focus on important time steps
4. Classification: Predict phonemes and tajweed rules
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any


class SpectrogramCNN(nn.Module):
    """
    CNN frontend for spectrogram feature extraction.
    Extracts hierarchical patterns from audio spectrograms.
    """

    def __init__(self, input_channels: int = 1):
        super(SpectrogramCNN, self).__init__()

        # Convolutional blocks
        self.conv_blocks = nn.Sequential(
            # Block 1: Low-level features (onsets, offsets)
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Downsample time/freq

            # Block 2: Mid-level features (phoneme patterns)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3: High-level features (tajweed patterns)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),  # Downsample time only

            # Block 4: Abstract features
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, None))  # Keep time dimension
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, freq, time) - spectrogram

        Returns:
            (batch, channels, time) - features per time step
        """
        # x: (B, C, F, T)
        x = self.conv_blocks(x)  # (B, 256, 1, T')
        x = x.squeeze(2)  # (B, 256, T')
        return x  # (B, channels, time)


class TajweedBiLSTM(nn.Module):
    """
    BiLSTM for temporal modeling of recitation.
    Captures dependencies before and after each phoneme.
    """

    def __init__(self, input_size: int, hidden_size: int = 256, num_layers: int = 2):
        super(TajweedBiLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if num_layers > 1 else 0.0
        )

        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: (batch, time, features)

        Returns:
            output: (batch, time, hidden_size * 2)
            (h_n, c_n): Hidden and cell states
        """
        output, (h_n, c_n) = self.lstm(x)
        return output, (h_n, c_n)


class AttentionLayer(nn.Module):
    """
    Attention mechanism to focus on important time steps.
    """

    def __init__(self, hidden_size: int):
        super(AttentionLayer, self).__init__()

        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, time, hidden_size)
            mask: (batch, time) - optional mask for padding

        Returns:
            context: (batch, hidden_size) - weighted sum
            weights: (batch, time) - attention weights
        """
        # Calculate attention scores
        scores = self.attention(x)  # (batch, time, 1)
        scores = scores.squeeze(-1)  # (batch, time)

        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # Softmax over time
        weights = F.softmax(scores, dim=1)  # (batch, time)

        # Weighted sum
        context = torch.bmm(weights.unsqueeze(1), x)  # (batch, 1, hidden_size)
        context = context.squeeze(1)  # (batch, hidden_size)

        return context, weights


class TajweedPhonemeModel(nn.Module):
    """
    Complete model for Quranic Tajweed and Phoneme Detection.

    Combines:
    - CNN frontend for spectrogram processing
    - BiLSTM for temporal modeling
    - Attention for focus
    - Multi-task heads for phoneme, tajweed, makhraj prediction
    """

    # Arabic phonemes (29 letters + hamzas)
    PHONEMES = [
        'ا', 'ب', 'ت', 'ث', 'ج', 'ح', 'خ', 'د', 'ذ', 'ر', 'ز', 'س', 'ش', 'ص',
        'ض', 'ط', 'ظ', 'ع', 'غ', 'ف', 'ق', 'ك', 'ل', 'م', 'ن', 'ه', 'و', 'ي',
        'ء', 'أ', 'إ', 'آ'
    ]  # 32 phonemes

    # Tajweed rules
    TAJWEED_RULES = [
        'none', 'ghunnah', 'madd_asli', 'madd_wajib', 'madd_jaiz',
        'qalqalah', 'ikhfa', 'idgham', 'iqlab', 'tafkheem', 'tarqiq'
    ]  # 11 classes

    # Makhraj categories
    MAKHRAJ_CATS = [
        'al_halq', 'al_lisan', 'ash_shafatan', 'al_khayshum', 'al_jawf'
    ]  # 5 categories

    def __init__(
        self,
        cnn_channels: int = 1,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.3
    ):
        super(TajweedPhonemeModel, self).__init__()

        # CNN frontend
        self.cnn = SpectrogramCNN(cnn_channels)

        # BiLSTM temporal model
        self.bilstm = TajweedBiLSTM(
            input_size=256,  # CNN output channels
            hidden_size=lstm_hidden,
            num_layers=lstm_layers
        )

        # Attention
        self.attention = AttentionLayer(lstm_hidden * 2)  # Bidirectional

        # Task-specific heads
        self.phoneme_classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, len(self.PHONEMES))
        )

        self.tajweed_classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, len(self.TAJWEED_RULES))
        )

        self.makhraj_classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, len(self.MAKHRAJ_CATS))
        )

    def forward(
        self,
        spectrogram: torch.Tensor,
        return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with multi-task outputs.

        Args:
            spectrogram: (batch, channels, freq, time)
            return_attention: Whether to return attention weights

        Returns:
            Dictionary with:
                - phonemes: (batch, time, num_phonemes)
                - tajweed: (batch, time, num_tajweed_rules)
                - makhraj: (batch, time, num_makhraj_cats)
                - attention: (batch, time) if return_attention=True
        """
        # CNN feature extraction
        cnn_features = self.cnn(spectrogram)  # (B, 256, T)
        cnn_features = cnn_features.transpose(1, 2)  # (B, T, 256)

        # BiLSTM temporal modeling
        lstm_output, _ = self.bilstm(cnn_features)  # (B, T, 512)

        # Attention (for global context)
        context, attn_weights = self.attention(lstm_output)

        # Broadcast context to all time steps
        context = context.unsqueeze(1).expand_as(lstm_output)  # (B, T, 512)

        # Combine with LSTM output
        combined = lstm_output + context  # Residual connection

        # Classification heads
        phonemes = self.phoneme_classifier(combined)  # (B, T, 32)
        tajweed = self.tajweed_classifier(combined)  # (B, T, 11)
        makhraj = self.makhraj_classifier(combined)  # (B, T, 5)

        outputs = {
            'phonemes': phonemes,
            'tajweed': tajweed,
            'makhraj': makhraj
        }

        if return_attention:
            outputs['attention'] = attn_weights

        return outputs

    def inference(self, spectrogram: torch.Tensor) -> Dict[str, Any]:
        """
        Inference mode with post-processing.

        Returns:
            Dictionary with predicted labels and confidences
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(spectrogram, return_attention=True)

            # Get predictions
            phoneme_preds = torch.argmax(outputs['phonemes'], dim=-1)
            tajweed_preds = torch.argmax(outputs['tajweed'], dim=-1)
            makhraj_preds = torch.argmax(outputs['makhraj'], dim=-1)

            # Get confidences
            phoneme_conf = F.softmax(outputs['phonemes'], dim=-1).max(dim=-1)[0]
            tajweed_conf = F.softmax(outputs['tajweed'], dim=-1).max(dim=-1)[0]
            makhraj_conf = F.softmax(outputs['makhraj'], dim=-1).max(dim=-1)[0]

            # Convert indices to labels
            batch_size = spectrogram.size(0)
            results = []
            for b in range(batch_size):
                results.append({
                    'phonemes': [self.PHONEMES[p] for p in phoneme_preds[b].cpu().numpy()],
                    'tajweed': [self.TAJWEED_RULES[t] for t in tajweed_preds[b].cpu().numpy()],
                    'makhraj': [self.MAKHRAJ_CATS[m] for m in makhraj_preds[b].cpu().numpy()],
                    'phoneme_confidence': phoneme_conf[b].cpu().numpy(),
                    'tajweed_confidence': tajweed_conf[b].cpu().numpy(),
                    'makhraj_confidence': makhraj_conf[b].cpu().numpy(),
                    'attention': outputs['attention'][b].cpu().numpy() if 'attention' in outputs else None
                })

        return results if len(results) > 1 else results[0]


def create_model(model_size: str = 'base', pretrained: bool = False) -> TajweedPhonemeModel:
    """
    Create model with specified size.

    Args:
        model_size: 'tiny', 'base', 'large'
        pretrained: Whether to load pretrained weights (if available)

    Returns:
        TajweedPhonemeModel instance
    """
    if model_size == 'tiny':
        model = TajweedPhonemeModel(lstm_hidden=128, lstm_layers=1, dropout=0.2)
    elif model_size == 'base':
        model = TajweedPhonemeModel(lstm_hidden=256, lstm_layers=2, dropout=0.3)
    elif model_size == 'large':
        model = TajweedPhonemeModel(lstm_hidden=512, lstm_layers=3, dropout=0.4)
    else:
        raise ValueError(f"Unknown model size: {model_size}")

    if pretrained:
        # TODO: Load pretrained weights
        pass

    return model


# Test the model
if __name__ == '__main__':
    # Create model
    model = create_model('base')
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")

    # Test forward pass
    batch_size = 2
    freq_bins = 128  # Mel spectrogram bins
    time_steps = 500  # Time steps

    x = torch.randn(batch_size, 1, freq_bins, time_steps)
    outputs = model(x)

    print(f"Phoneme output shape: {outputs['phonemes'].shape}")
    print(f"Tajweed output shape: {outputs['tajweed'].shape}")
    print(f"Makhraj output shape: {outputs['makhraj'].shape}")

    # Test inference
    results = model.inference(x)
    print(f"\nInference result keys: {results.keys()}")

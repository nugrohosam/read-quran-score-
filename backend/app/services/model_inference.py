"""
Model Inference Service for Tajweed/Phoneme Detection

Loads trained PyTorch model and provides inference API.
"""

import torch
import numpy as np
import librosa
from pathlib import Path
from typing import Dict, Any, List
import logging

from app.ml.models import TajweedPhonemeModel

logger = logging.getLogger(__name__)


class ModelInferenceService:
    """
    Service for loading and running inference with trained Tajweed model.
    """

    def __init__(
        self,
        model_path: str = None,
        model_size: str = 'base',
        device: str = 'auto',
        sample_rate: int = 16000
    ):
        """
        Initialize inference service.

        Args:
            model_path: Path to trained model checkpoint
            model_size: Model size if no checkpoint provided
            device: Device to use ('cuda', 'cpu', or 'auto')
            sample_rate: Audio sample rate
        """
        self.sample_rate = sample_rate
        self.n_mels = 128
        self.n_fft = 2048
        self.hop_length = 512

        # Determine device
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        logger.info(f"Using device: {self.device}")

        # Load model
        self.model = None
        self.load_model(model_path, model_size)

    def load_model(self, model_path: str = None, model_size: str = 'base'):
        """Load model from checkpoint or create new model."""
        if model_path and Path(model_path).exists():
            logger.info(f"Loading model from {model_path}")
            try:
                checkpoint = torch.load(model_path, map_location=self.device)

                # Determine model size from checkpoint if possible
                self.model = TajweedPhonemeModel()

                # Load state dict
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.to(self.device)
                self.model.eval()

                logger.info(f"Model loaded successfully from epoch {checkpoint.get('epoch', 'unknown')}")
                logger.info(f"Validation loss: {checkpoint.get('val_loss', 'unknown')}")
                return

            except Exception as e:
                logger.error(f"Error loading checkpoint: {e}")
                logger.info("Creating new model instead")

        # Create new model
        logger.info(f"Creating {model_size} model")
        if model_size == 'tiny':
            self.model = TajweedPhonemeModel(lstm_hidden=128, lstm_layers=1, dropout=0.2)
        elif model_size == 'base':
            self.model = TajweedPhonemeModel(lstm_hidden=256, lstm_layers=2, dropout=0.3)
        elif model_size == 'large':
            self.model = TajweedPhonemeModel(lstm_hidden=512, lstm_layers=3, dropout=0.4)

        self.model.to(self.device)
        self.model.eval()

        logger.warning("Using untrained model! Please train the model first.")

    def preprocess_audio(self, audio: np.ndarray) -> torch.Tensor:
        """
        Preprocess audio for model input.

        Args:
            audio: Audio array (float32, sample_rate)

        Returns:
            Spectrogram tensor (1, 1, n_mels, time)
        """
        # Ensure float32
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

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

        # Convert to tensor
        spectrogram = torch.FloatTensor(spectrogram).unsqueeze(0).unsqueeze(0)  # (1, 1, n_mels, time)

        return spectrogram

    def infer(self, audio: np.ndarray) -> Dict[str, Any]:
        """
        Run inference on audio.

        Args:
            audio: Audio array (float32, sample_rate)

        Returns:
            Dictionary with predictions
        """
        if self.model is None:
            raise RuntimeError("Model not loaded!")

        # Preprocess
        spectrogram = self.preprocess_audio(audio)
        spectrogram = spectrogram.to(self.device)

        # Run inference
        with torch.no_grad():
            results = self.model.inference(spectrogram)

        return results

    def batch_infer(self, audio_files: List[np.ndarray]) -> List[Dict[str, Any]]:
        """
        Run inference on multiple audio files.

        Args:
            audio_files: List of audio arrays

        Returns:
            List of prediction dictionaries
        """
        results = []

        for audio in audio_files:
            result = self.infer(audio)
            results.append(result)

        return results

    def evaluate_ayah(
        self,
        audio: np.ndarray,
        expected_text: str,
        expected_letters: List[str]
    ) -> Dict[str, Any]:
        """
        Evaluate recitation against expected ayah.

        Args:
            audio: Recorded audio
            expected_text: Expected Arabic text
            expected_letters: List of expected letters

        Returns:
            Evaluation results with scores
        """
        # Run inference
        predictions = self.infer(audio)

        # Get predicted phonemes
        predicted_phonemes = predictions['phonemes']
        phoneme_confidences = predictions['phoneme_confidence']

        # Get predicted tajweed
        predicted_tajweed = predictions['tajweed']
        tajweed_confidences = predictions['tajweed_confidence']

        # Get predicted makhraj
        predicted_makhraj = predictions['makhraj']
        makhraj_confidences = predictions['makhraj_confidence']

        # Calculate metrics
        letter_results = []

        for i, expected_letter in enumerate(expected_letters):
            if i >= len(predicted_phonemes):
                break

            predicted = predicted_phonemes[i]
            is_match = predicted == expected_letter
            confidence = phoneme_confidences[i]

            letter_results.append({
                'char': expected_letter,
                'index': i,
                'expected': expected_letter,
                'actual': predicted,
                'is_match': is_match,
                'confidence': float(confidence),
                'tajweed': predicted_tajweed[i] if i < len(predicted_tajweed) else 'none',
                'tajweed_confidence': float(tajweed_confidences[i]) if i < len(tajweed_confidences) else 0.0,
                'makhraj': predicted_makhraj[i] if i < len(predicted_makhraj) else 'unknown',
                'makhraj_confidence': float(makhraj_confidences[i]) if i < len(makhraj_confidences) else 0.0
            })

        # Calculate overall scores
        if letter_results:
            letter_accuracy = sum(r['is_match'] for r in letter_results) / len(letter_results)
            avg_confidence = np.mean([r['confidence'] for r in letter_results])
        else:
            letter_accuracy = 0.0
            avg_confidence = 0.0

        return {
            'letter_results': letter_results,
            'letter_accuracy': float(letter_accuracy),
            'avg_confidence': float(avg_confidence),
            'predictions': predictions
        }


# Global inference service instance
_inference_service = None


def get_inference_service(
    model_path: str = None,
    model_size: str = 'base',
    device: str = 'auto'
) -> ModelInferenceService:
    """
    Get or create global inference service instance.

    Args:
        model_path: Path to trained model checkpoint
        model_size: Model size if no checkpoint
        device: Device to use

    Returns:
        ModelInferenceService instance
    """
    global _inference_service

    if _inference_service is None:
        _inference_service = ModelInferenceService(
            model_path=model_path,
            model_size=model_size,
            device=device
        )

    return _inference_service

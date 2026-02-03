import whisper
import numpy as np
import torch
from typing import Dict, Any, List, Tuple
import logging

logger = logging.getLogger(__name__)


class ArabicTranscriber:
    """
    Arabic speech recognition using OpenAI Whisper.
    Provides transcription with word-level timestamps for Quranic Arabic.
    """

    def __init__(self, model_size: str = "base"):
        """
        Initialize Whisper model.

        Args:
            model_size: Model size - tiny, base, small, medium, large
                        'base' is good balance of speed/accuracy for Arabic
        """
        self.model_size = model_size
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load Whisper model (lazy loading on first use)."""
        try:
            logger.info(f"Loading Whisper model: {self.model_size}")
            self.model = whisper.load_model(self.model_size)
            logger.info("Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """
        Transcribe Arabic audio with word-level timestamps.

        Args:
            audio: Audio array (float32, normalized to [-1, 1])
            sample_rate: Sample rate (should be 16000)

        Returns:
            {
                'text': str,  # Full transcription
                'words': [   # Word-level segments
                    {
                        'word': str,
                        'start': float,
                        'end': float,
                        'confidence': float
                    }
                ],
                'language': str,
                'duration': float
            }
        """
        if self.model is None:
            self._load_model()

        try:
            # Ensure audio is float32 and normalized
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)

            # Transcribe with word timestamps
            result = self.model.transcribe(
                audio,
                language='ar',  # Arabic
                task='transcribe',
                word_timestamps=True,
                fp16=torch.cuda.is_available()  # Use FP16 if GPU available
            )

            # Extract word-level information
            words = []
            if 'segments' in result:
                for segment in result['segments']:
                    if 'words' in segment:
                        for word_info in segment['words']:
                            words.append({
                                'word': word_info['word'].strip(),
                                'start': word_info['start'],
                                'end': word_info['end'],
                                'confidence': word_info.get('probability', 0.9)
                            })

            return {
                'text': result.get('text', '').strip(),
                'words': words,
                'language': result.get('language', 'ar'),
                'duration': result.get('duration', 0)
            }

        except Exception as e:
            logger.error(f"Transcription error: {e}")
            raise ValueError(f"Failed to transcribe audio: {str(e)}")

    def get_available_models(self) -> List[str]:
        """Return list of available Whisper model sizes."""
        return ['tiny', 'base', 'small', 'medium', 'large']

    def change_model(self, model_size: str):
        """
        Change to a different model size.

        Args:
            model_size: New model size to load
        """
        if model_size not in self.get_available_models():
            raise ValueError(f"Invalid model size: {model_size}")

        if model_size != self.model_size:
            logger.info(f"Switching from {self.model_size} to {model_size}")
            self.model_size = model_size
            self.model = None  # Will reload on next use
            self._load_model()


# Global instance (lazy loaded)
_transcriber_instance = None


def get_transcriber(model_size: str = "base") -> ArabicTranscriber:
    """
    Get or create global transcriber instance.

    Args:
        model_size: Whisper model size (default: 'base')

    Returns:
        ArabicTranscriber instance
    """
    global _transcriber_instance

    if _transcriber_instance is None:
        _transcriber_instance = ArabicTranscriber(model_size)

    return _transcriber_instance

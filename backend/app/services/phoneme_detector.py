import numpy as np
import librosa
from scipy.spatial.distance import euclidean
from typing import Dict, Any, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class PhonemeDetector:
    """
    Detect Arabic phonemes from audio using MFCC feature matching.
    This is a prototype implementation - production would use trained CNN/LSTM.
    """

    # Arabic letter phoneme templates (simplified MFCC patterns)
    # These are reference patterns for common Arabic phonemes
    PHONEME_TEMPLATES = {
        # Throat letters (al-halq)
        'أ': {'mfcc_mean': -2.5, 'energy': 0.015, 'zcr': 0.15, 'category': 'halq'},
        'ه': {'mfcc_mean': -1.8, 'energy': 0.012, 'zcr': 0.12, 'category': 'halq'},
        'ح': {'mfcc_mean': -3.2, 'energy': 0.020, 'zcr': 0.18, 'category': 'halq'},
        'ع': {'mfcc_mean': -2.8, 'energy': 0.018, 'zcr': 0.16, 'category': 'halq'},
        'غ': {'mfcc_mean': -3.0, 'energy': 0.022, 'zcr': 0.17, 'category': 'halq'},
        'خ': {'mfcc_mean': -2.6, 'energy': 0.019, 'zcr': 0.19, 'category': 'halq'},

        # Tongue letters (al-lisan)
        'ق': {'mfcc_mean': -1.5, 'energy': 0.035, 'zcr': 0.08, 'category': 'lisan'},
        'ك': {'mfcc_mean': -1.2, 'energy': 0.030, 'zcr': 0.09, 'category': 'lisan'},
        'ل': {'mfcc_mean': -1.0, 'energy': 0.025, 'zcr': 0.10, 'category': 'lisan'},
        'ن': {'mfcc_mean': -1.4, 'energy': 0.028, 'zcr': 0.11, 'category': 'lisan'},
        'ر': {'mfcc_mean': -0.8, 'energy': 0.022, 'zcr': 0.07, 'category': 'lisan'},
        'ت': {'mfcc_mean': -1.3, 'energy': 0.032, 'zcr': 0.12, 'category': 'lisan'},
        'د': {'mfcc_mean': -1.1, 'energy': 0.028, 'zcr': 0.09, 'category': 'lisan'},
        'ط': {'mfcc_mean': -1.6, 'energy': 0.038, 'zcr': 0.08, 'category': 'lisan'},
        'س': {'mfcc_mean': -0.9, 'energy': 0.020, 'zcr': 0.25, 'category': 'lisan'},
        'ص': {'mfcc_mean': -1.2, 'energy': 0.022, 'zcr': 0.22, 'category': 'lisan'},
        'ذ': {'mfcc_mean': -1.0, 'energy': 0.018, 'zcr': 0.24, 'category': 'lisan'},
        'ز': {'mfcc_mean': -0.7, 'energy': 0.016, 'zcr': 0.26, 'category': 'lisan'},
        'ش': {'mfcc_mean': -1.1, 'energy': 0.019, 'zcr': 0.28, 'category': 'lisan'},
        'ض': {'mfcc_mean': -1.4, 'energy': 0.024, 'zcr': 0.20, 'category': 'lisan'},
        'ظ': {'mfcc_mean': -1.3, 'energy': 0.021, 'zcr': 0.23, 'category': 'lisan'},
        'ي': {'mfcc_mean': -0.6, 'energy': 0.015, 'zcr': 0.06, 'category': 'lisan'},
        'ج': {'mfcc_mean': -1.2, 'energy': 0.033, 'zcr': 0.10, 'category': 'lisan'},

        # Lip letters (ash-shafatan)
        'ب': {'mfcc_mean': -0.5, 'energy': 0.040, 'zcr': 0.05, 'category': 'shafatan'},
        'م': {'mfcc_mean': -0.4, 'energy': 0.038, 'zcr': 0.04, 'category': 'shafatan'},
        'و': {'mfcc_mean': -0.3, 'energy': 0.035, 'zcr': 0.03, 'category': 'shafatan'},
        'ف': {'mfcc_mean': -0.7, 'energy': 0.030, 'zcr': 0.15, 'category': 'shafatan'},
    }

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def detect_phonemes(self, audio: np.ndarray, expected_letters: List[str]) -> List[Dict[str, Any]]:
        """
        Detect phonemes from audio and match against expected letters.

        Args:
            audio: Audio array
            expected_letters: List of expected Arabic letters

        Returns:
            List of detected phonemes with confidence scores
        """
        # Segment audio into phoneme-sized chunks
        segments = self._segment_audio(audio, len(expected_letters))

        results = []
        for i, (segment, expected_char) in enumerate(zip(segments, expected_letters)):
            if expected_char in ['ِ', 'َ', 'ُ', 'ْ', 'ً', 'ٌ', 'ٍ', 'ّ', 'ٰ', 'ٓ', 'ٔ', 'ٖ', 'ٗ', '٘', 'ٙ', 'ٚ', 'ٛ', 'ٜ', 'ٝ']:
                # Skip diacritics
                continue

            features = self._extract_features(segment)
            detected = self._match_phoneme(features, expected_char)

            results.append({
                'index': i,
                'expected': expected_char,
                'detected': detected['phoneme'],
                'confidence': detected['confidence'],
                'features': features,
                'is_match': detected['phoneme'] == expected_char
            })

        return results

    def _segment_audio(self, audio: np.ndarray, num_segments: int) -> List[np.ndarray]:
        """
        Segment audio into approximately equal parts for phoneme detection.
        In production, this would use onset detection/vad.
        """
        segment_length = len(audio) // num_segments
        segments = []

        for i in range(num_segments):
            start = i * segment_length
            end = start + segment_length if i < num_segments - 1 else len(audio)
            segment = audio[start:end]
            segments.append(segment)

        return segments

    def _extract_features(self, audio_segment: np.ndarray) -> Dict[str, float]:
        """
        Extract features from audio segment for phoneme classification.

        Returns:
            {
                'mfcc_mean': float,
                'energy': float,
                'zcr': float,
                'spectral_centroid': float,
                'duration': float
            }
        """
        if len(audio_segment) < 100:
            # Too short, return default values
            return {
                'mfcc_mean': 0.0,
                'energy': 0.0,
                'zcr': 0.0,
                'spectral_centroid': 1500.0,
                'duration': 0.0
            }

        # MFCCs
        mfcc = librosa.feature.mfcc(y=audio_segment, sr=self.sample_rate, n_mfcc=13)
        mfcc_mean = np.mean(mfcc[0])  # First MFCC coefficient

        # Energy
        energy = np.mean(audio_segment ** 2)

        # Zero Crossing Rate
        zcr = np.mean(librosa.feature.zero_crossing_rate(audio_segment))

        # Spectral Centroid
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio_segment, sr=self.sample_rate))

        # Duration
        duration = len(audio_segment) / self.sample_rate

        return {
            'mfcc_mean': float(mfcc_mean),
            'energy': float(energy),
            'zcr': float(zcr),
            'spectral_centroid': float(spectral_centroid),
            'duration': float(duration)
        }

    def _match_phoneme(self, features: Dict[str, float], expected_char: str) -> Dict[str, Any]:
        """
        Match extracted features to known phoneme templates.

        Returns:
            {
                'phoneme': str,
                'confidence': float
            }
        """
        if expected_char not in self.PHONEME_TEMPLATES:
            # Unknown letter, return expected with low confidence
            return {
                'phoneme': expected_char,
                'confidence': 0.5
            }

        template = self.PHONEME_TEMPLATES[expected_char]

        # Calculate similarity score
        similarity = self._calculate_similarity(features, template)

        # Determine phoneme based on closest match
        best_match = expected_char
        best_score = similarity

        # Try to find better match among all phonemes
        for phoneme, temp in self.PHONEME_TEMPLATES.items():
            score = self._calculate_similarity(features, temp)
            if score > best_score:
                best_score = score
                best_match = phoneme

        # Calculate confidence based on similarity
        confidence = min(1.0, max(0.0, best_score))

        return {
            'phoneme': best_match,
            'confidence': confidence
        }

    def _calculate_similarity(self, features: Dict[str, float], template: Dict[str, float]) -> float:
        """
        Calculate similarity between extracted features and template.
        Returns score between 0 and 1.
        """
        # Weighted distance calculation
        weights = {
            'mfcc_mean': 0.3,
            'energy': 0.3,
            'zcr': 0.2,
            'spectral_centroid': 0.2
        }

        total_distance = 0.0
        total_weight = 0.0

        for feature, weight in weights.items():
            if feature in features and feature in template:
                # Normalize distance (divide by typical range)
                if feature == 'mfcc_mean':
                    distance = abs(features[feature] - template[feature]) / 4.0
                elif feature == 'energy':
                    distance = abs(features[feature] - template[feature]) / 0.05
                elif feature == 'zcr':
                    distance = abs(features[feature] - template[feature]) / 0.3
                elif feature == 'spectral_centroid':
                    distance = abs(features[feature] - template[feature]) / 3000.0
                else:
                    distance = 0.0

                total_distance += distance * weight
                total_weight += weight

        if total_weight == 0:
            return 0.5

        avg_distance = total_distance / total_weight

        # Convert distance to similarity (1 - distance, but bounded)
        similarity = max(0.0, 1.0 - avg_distance)

        return similarity


# Global instance
phoneme_detector = PhonemeDetector()

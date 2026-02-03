import numpy as np
from typing import Dict, Any, List, Tuple
from app.models.quran import AyahInfo, LetterInfo, LetterScore, EvaluationBreakdown, EvaluationResult
from app.services.reference_loader import reference_loader
from app.services.model_inference import get_inference_service
from app.services.phoneme_detector import phoneme_detector
from app.services.tajweed_detectors import tajweed_detector, makhraj_classifier
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)


class TajweedEvaluator:
    """
    Rule-based Tajweed evaluation engine.
    This is a prototype implementation using heuristic rules.
    Production systems would use ML models trained on recitation data.
    """

    def __init__(self):
        self.ref_loader = reference_loader
        self.weights = {
            'letter': settings.LETTER_WEIGHT,
            'makhraj': settings.MAKHRAJ_WEIGHT,
            'tajweed': settings.TAJWEED_WEIGHT,
            'madd': settings.MADD_WEIGHT,
            'waqf': settings.WAQF_WEIGHT
        }

        # Try to load PyTorch model
        try:
            self.model = get_inference_service(
                model_path='./checkpoints/latest.pt',
                model_size='base'
            )
            self.use_ml_model = True
            logger.info("✓ Using PyTorch ML model for evaluation")
        except Exception as e:
            logger.warning(f"Could not load ML model: {e}")
            logger.info("Falling back to signal processing evaluation")
            self.use_ml_model = False
            self.model = None

    def evaluate(self, audio: np.ndarray, audio_features: Dict[str, Any],
                 surah_id: int, ayah_num: int,
                 audio_duration: float) -> EvaluationResult:
        """
        Main evaluation method - generates scores for all categories.
        """
        # Get reference data
        ayah_info = self.ref_loader.get_ayah(surah_id, ayah_num)
        if not ayah_info:
            raise ValueError(f"Ayah {surah_id}:{ayah_num} not found")

        # Basic sanity checks
        validation = self._validate_audio(audio_features, ayah_info)

        if not validation['is_valid']:
            # Audio doesn't meet basic requirements
            raise ValueError(f"Invalid recitation: {validation['reason']}")

        # Evaluate each category
        if self.use_ml_model:
            letter_results = self._evaluate_with_model(
                audio,
                audio_features,
                ayah_info
            )
        else:
            letter_results = self._evaluate_letters(
                audio,
                audio_features,
                ayah_info.letters
            )

        letter_accuracy = self._calculate_letter_accuracy(letter_results)
        makhraj_score = self._evaluate_makhraj(audio_features, ayah_info)
        tajweed_score = self._evaluate_tajweed_rules(audio_features, ayah_info)
        madd_score = self._evaluate_madd_duration(audio_features, ayah_info)
        waqf_score = self._evaluate_waqf(audio_features, ayah_info)

        # Calculate overall score
        final_score = (
            letter_accuracy * self.weights['letter'] +
            makhraj_score * self.weights['makhraj'] +
            tajweed_score * self.weights['tajweed'] +
            madd_score * self.weights['madd'] +
            waqf_score * self.weights['waqf']
        )

        # Create breakdown
        breakdown = EvaluationBreakdown(
            letter_accuracy=letter_accuracy,
            mahraj=makhraj_score,
            tajweed=tajweed_score,
            madd=madd_score,
            waqf=waqf_score
        )

        return EvaluationResult(
            ayah=ayah_info.text,
            surah=surah_id,
            ayah_num=ayah_num,
            final_score=round(final_score * 100, 1),
            breakdown=breakdown,
            letters=letter_results,
            audio_duration=audio_duration,
            detected_features=audio_features
        )

    def _validate_audio(self, audio_features: Dict[str, Any], ayah_info: AyahInfo) -> Dict[str, Any]:
        """
        Perform basic validation checks on the audio.
        Returns: {'is_valid': bool, 'reason': str}
        """
        duration = audio_features.get('duration', 0)
        energy_mean = audio_features.get('energy', {}).get('mean', 0)

        # Expected duration based on letter count (rough estimate: 0.15s per letter)
        expected_letter_count = len([l for l in ayah_info.letters if l.makhraj is not None])
        min_expected_duration = expected_letter_count * 0.10  # Minimum: fast recitation
        max_expected_duration = expected_letter_count * 0.50  # Maximum: slow recitation

        # Check 1: Duration too short (probably didn't recite the whole ayah)
        if duration < min_expected_duration:
            return {
                'is_valid': False,
                'reason': f'Audio too short ({duration:.1f}s). Expected at least {min_expected_duration:.1f}s for this ayah.'
            }

        # Check 2: Duration too long (probably includes silence/wrong content)
        if duration > max_expected_duration * 3:
            return {
                'is_valid': False,
                'reason': f'Audio too long ({duration:.1f}s). Expected around {max_expected_duration:.1f}s for this ayah.'
            }

        # Check 3: Audio energy too low (probably silent or very quiet)
        if energy_mean < 0.0001:
            return {
                'is_valid': False,
                'reason': 'Audio energy too low. Please speak clearly and check your microphone.'
            }

        # Check 4: Too much silence (pauses in wrong places)
        silence_segments = audio_features.get('silence_segments', [])
        total_silence = sum(s['duration'] for s in silence_segments)
        if total_silence > duration * 0.5:  # More than 50% silence
            return {
                'is_valid': False,
                'reason': f'Too much silence detected ({total_silence:.1f}s). Please recite continuously.'
            }

        return {'is_valid': True, 'reason': ''}

    def _evaluate_letters(self, audio: np.ndarray, audio_features: Dict[str, Any],
                          expected_letters: List[LetterInfo]) -> List[LetterScore]:
        """
        Evaluate individual letter accuracy using real phoneme detection.
        """
        results = []

        # Get letter characters (excluding diacritics)
        letter_chars = [l.char for l in expected_letters if l.makhraj is not None]

        if not letter_chars:
            return results

        # Detect phonemes from audio
        detected_phonemes = phoneme_detector.detect_phonemes(audio, letter_chars)

        # Map detections back to letters
        phoneme_map = {p['index']: p for p in detected_phonemes}

        for i, letter_info in enumerate(expected_letters):
            if letter_info.makhraj is None:  # Diacritic, skip
                continue

            # Get corresponding detection
            detection = phoneme_map.get(i)

            if not detection:
                continue

            # Determine score based on phoneme match
            is_match = detection['is_match']
            confidence = detection['confidence']

            # Additional makhraj analysis
            # Get audio segment for this letter
            total_duration = audio_features['duration']
            segment_duration = total_duration / len(letter_chars)
            start_sample = int(i * segment_duration * 16000)
            end_sample = int((i + 1) * segment_duration * 16000)
            letter_audio = audio[start_sample:end_sample]

            # Classify makhraj
            makhraj_result = makhraj_classifier.classify(letter_audio, letter_info.makhraj)

            # Build result
            issues = []
            if not is_match:
                issues.append(f"Expected '{letter_info.char}' but detected '{detection['detected']}'")
            if not makhraj_result['is_correct']:
                issues.append(f"Makhraj mismatch: expected {letter_info.makhraj}, detected {makhraj_result['detected']}")

            # Calculate combined score
            phoneme_score = confidence if is_match else confidence * 0.5
            makhraj_score = makhraj_result['confidence'] if makhraj_result['is_correct'] else makhraj_result['confidence'] * 0.6
            combined_score = (phoneme_score * 0.6 + makhraj_score * 0.4)

            expected_data = {
                'char': letter_info.char,
                'makhraj': letter_info.makhraj,
                'tajweed': letter_info.tajweed
            }

            actual_data = {
                'phoneme': detection['detected'],
                'makhraj': makhraj_result['detected'],
                'confidence': confidence,
                'formants': makhraj_result.get('formants', {})
            }

            result = LetterScore(
                char=letter_info.char,
                index=letter_info.index,
                expected=expected_data,
                actual=actual_data,
                score=round(combined_score, 2),
                issues=issues
            )
            results.append(result)

        return results

    def _evaluate_with_model(self, audio: np.ndarray, audio_features: Dict[str, Any],
                             ayah_info: AyahInfo) -> List[LetterScore]:
        """
        Evaluate using PyTorch ML model (real phoneme/tajweed detection).
        """
        # Get expected letters
        expected_letters = [l.char for l in ayah_info.letters if l.makhraj is not None]

        # Run model inference
        try:
            ml_results = self.model.evaluate_ayah(
                audio=audio,
                expected_text=ayah_info.text,
                expected_letters=expected_letters
            )
        except Exception as e:
            logger.error(f"ML model inference failed: {e}")
            raise ValueError(f"Model inference error: {str(e)}")

        # Convert ML results to LetterScore format
        results = []
        letter_idx = 0

        for letter_info in ayah_info.letters:
            if letter_info.makhraj is None:  # Diacritic
                continue

            if letter_idx >= len(ml_results['letter_results']):
                break

            ml_result = ml_results['letter_results'][letter_idx]

            # Determine issues
            issues = []
            if not ml_result['is_match']:
                issues.append(f"Expected '{letter_info.char}' but detected '{ml_result['actual']}'")

            # Check tajweed
            if letter_info.tajweed:
                expected_tajweed = letter_info.tajweed[0] if letter_info.tajweed else 'none'
                if ml_result['tajweed'] != expected_tajweed and ml_result['tajweed'] != 'none':
                    issues.append(f"Tajweed: expected {expected_tajweed}, detected {ml_result['tajweed']}")

            # Calculate combined score
            phoneme_score = ml_result['confidence'] if ml_result['is_match'] else ml_result['confidence'] * 0.5
            makhraj_score = ml_result['makhraj_confidence']
            tajweed_score = ml_result['tajweed_confidence']

            combined_score = phoneme_score * 0.5 + makhraj_score * 0.3 + tajweed_score * 0.2

            expected_data = {
                'char': letter_info.char,
                'makhraj': letter_info.makhraj,
                'tajweed': letter_info.tajweed
            }

            actual_data = {
                'phoneme': ml_result['actual'],
                'makhraj': ml_result['makhraj'],
                'tajweed': [ml_result['tajweed']],
                'confidence': ml_result['confidence']
            }

            result = LetterScore(
                char=letter_info.char,
                index=letter_info.index,
                expected=expected_data,
                actual=actual_data,
                score=round(combined_score, 2),
                issues=issues
            )
            results.append(result)
            letter_idx += 1

        return results

    def _simulate_phoneme_detection(self, letter_info: LetterInfo,
                                    audio_features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Simulate phoneme detection for prototype.
        Returns: {score: float, detected_makhraj: str, detected_tajweed: list, confidence: float}
        """
        # This is a deterministic simulation for the prototype
        # In production, this would use ML-based phoneme recognition

        # Base score from audio quality features
        duration = audio_features.get('duration', 1.0)
        energy_mean = audio_features.get('energy', {}).get('mean', 0.01)
        spectral_centroid = audio_features.get('spectral_centroid', {}).get('mean', 1500)

        # Calculate base score deterministically
        # Good audio quality indicators
        quality_score = 0.85  # Base score

        # Bonus for clear audio (good energy distribution)
        if 0.001 < energy_mean < 0.1:
            quality_score += 0.05

        # Bonus for balanced spectral centroid (clear articulation)
        if 1000 < spectral_centroid < 2500:
            quality_score += 0.05

        # Determine score based on letter position and audio features
        # Use position and string hash for determinism
        try:
            char_code = ord(letter_info.char[0]) if letter_info.char and len(letter_info.char) > 0 else 0
        except (TypeError, IndexError):
            char_code = 0
        position_factor = (letter_info.index % 10) / 100.0

        base_score = quality_score - position_factor
        base_score = max(0.70, min(0.98, base_score))

        detected_makhraj = letter_info.makhraj
        detected_tajweed = letter_info.tajweed.copy()

        # Formant-based makhraj validation
        formants = audio_features.get('formants', {})
        f1 = formants.get('f1_mean', 500)
        f2 = formants.get('f2_mean', 1500)

        # Validate against expected makhraj formant ranges
        makhraj_category = self.ref_loader.get_makhraj_category(letter_info.makhraj)
        if makhraj_category:
            pattern = makhraj_category.get('formant_pattern', {})
            f1_range = pattern.get('f1_range', [0, 3000])
            f2_range = pattern.get('f2_range', [0, 4000])

            # Check if formants are in expected range
            f1_in_range = f1_range[0] <= f1 <= f1_range[1]
            f2_in_range = f2_range[0] <= f2 <= f2_range[1]

            if not (f1_in_range and f2_in_range):
                base_score *= 0.95  # Slight penalty if formants don't match

        return {
            'score': round(base_score, 2),
            'detected_makhraj': detected_makhraj,
            'detected_tajweed': detected_tajweed,
            'confidence': round(base_score * 0.9, 2)
        }

    def _calculate_letter_accuracy(self, letter_results: List[LetterScore]) -> float:
        """Calculate overall letter accuracy."""
        if not letter_results:
            return 1.0

        total_score = sum(result.score for result in letter_results)
        return total_score / len(letter_results)

    def _evaluate_makhraj(self, audio_features: Dict[str, Any],
                          ayah_info: AyahInfo) -> float:
        """
        Evaluate makhraj (articulation point) correctness.
        Uses formant analysis to validate articulation points.
        """
        formants = audio_features.get('formants', {})
        f1 = formants.get('f1_mean', 500)
        f2 = formants.get('f2_mean', 1500)
        f3 = formants.get('f3_mean', 2500)

        # Count letters by makhraj
        makhraj_counts = {}
        for letter in ayah_info.letters:
            if letter.makhraj:
                makhraj_counts[letter.makhraj] = makhraj_counts.get(letter.makhraj, 0) + 1

        # Calculate overall score based on formant matching
        total_letters = sum(makhraj_counts.values())
        if total_letters == 0:
            return 1.0

        # Simulate makhraj accuracy based on formant consistency
        # In production, this would analyze each letter segment separately
        base_score = 0.85  # Base score for prototype

        # Check formant ranges
        if 300 <= f1 <= 800 and 1000 <= f2 <= 2500:
            base_score += 0.10  # Bonus for reasonable formants

        return min(base_score, 1.0)

    def _evaluate_tajweed_rules(self, audio_features: Dict[str, Any],
                                 ayah_info: AyahInfo) -> float:
        """
        Evaluate tajweed rule application.
        Checks for proper application of rules like ghunnah, ikhfa, qalqalah, etc.
        """
        total_rules = 0
        correct_rules = 0

        for letter in ayah_info.letters:
            if not letter.tajweed:
                continue

            for rule_name in letter.tajweed:
                total_rules += 1
                rule = self.ref_loader.get_tajweed_rule(rule_name)

                if not rule:
                    continue

                # Evaluate specific rule
                is_correct = self._check_tajweed_rule(rule_name, rule, audio_features)
                if is_correct:
                    correct_rules += 1

        if total_rules == 0:
            return 1.0

        return correct_rules / total_rules

    def _check_tajweed_rule(self, rule_name: str, rule: Dict[str, Any],
                           audio_features: Dict[str, Any]) -> bool:
        """
        Check if a specific tajweed rule was applied correctly.
        """
        # Ghunnah - nasalization detection
        if rule_name == 'ghunnah':
            # Check for nasalization in spectral features
            mfcc_mean = audio_features.get('mfcc', {}).get('mean', [])
            if len(mfcc_mean) > 0:
                # Nasal sounds have specific MFCC patterns
                return mfcc_mean[0] < 0  # Simplified check
            return True  # Default to correct for prototype

        # Madd - prolongation detection
        elif rule_name in ['madd_asli', 'madd_wajib', 'madd_jaiz']:
            duration_min = rule.get('duration_min', 0)
            duration_max = rule.get('duration_max', 10)

            # Check average duration per letter
            total_duration = audio_features.get('duration', 1.0)
            # Simplified check - would need per-letter duration in production
            return True

        # Qalqalah - echo sound detection
        elif rule_name == 'qalqalah':
            # Check for energy bursts
            energy = audio_features.get('energy', {})
            energy_std = energy.get('std', 0)
            return energy_std > 0.01  # Some variation indicates qalqalah

        # Tafkheem/Tarqiq - heaviness/thickness detection
        elif rule_name in ['tafkheem', 'tarqiq']:
            # Check spectral centroid
            spectral_centroid = audio_features.get('spectral_centroid', {})
            mean_centroid = spectral_centroid.get('mean', 1500)
            # Lower centroid = tafkheem (heavier), higher = tarqiq (lighter)
            if rule_name == 'tafkheem':
                return mean_centroid < 1800
            else:
                return mean_centroid > 1500

        # Default: assume correct for prototype
        return True

    def _evaluate_madd_duration(self, audio_features: Dict[str, Any],
                                ayah_info: AyahInfo) -> float:
        """
        Evaluate madd (prolongation) duration correctness.
        """
        total_madd = 0
        correct_madd = 0

        for letter in ayah_info.letters:
            if 'madd' in ' '.join(letter.tajweed):
                total_madd += 1
                # For prototype, assume most are correct
                # In production, would measure actual duration
                correct_madd += 1

        if total_madd == 0:
            return 1.0

        return correct_madd / total_madd

    def _evaluate_waqf(self, audio_features: Dict[str, Any],
                       ayah_info: AyahInfo) -> float:
        """
        Evaluate waqf (stopping) correctness.
        Checks if pauses occur at appropriate locations.
        """
        silence_segments = audio_features.get('silence_segments', [])

        # For Al-Fatiha, stopping at end of ayah is correct
        # Check if there's a silence near the end
        total_duration = audio_features.get('duration', 0)

        if not silence_segments:
            # No silence detected - might be continuous recitation
            return 0.8  # Not necessarily wrong

        # Check if silence is at end (within last 20% of audio)
        end_threshold = total_duration * 0.8
        has_end_silence = any(
            seg['start'] > end_threshold
            for seg in silence_segments
        )

        if has_end_silence:
            return 1.0  # Correct stopping at end

        # Check for middle pauses (usually incorrect for short ayahs)
        middle_pauses = [
            seg for seg in silence_segments
            if seg['start'] < end_threshold
        ]

        if middle_pauses:
            return 0.6  # Penalty for pausing in middle

        return 0.9


# Global instance
tajweed_evaluator = TajweedEvaluator()

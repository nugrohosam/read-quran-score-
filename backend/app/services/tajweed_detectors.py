import numpy as np
import librosa
from scipy.signal import find_peaks
from typing import Dict, Any, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class TajweedRuleDetector:
    """
    Detect tajweed rules from audio using signal processing.
    These detectors analyze audio characteristics to identify rule application.
    """

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def detect_ghunnah(self, audio: np.ndarray, nasal_letters: List[str]) -> Dict[str, Any]:
        """
        Detect Ghunnah (nasalization) in noon/meem letters.

        Signs:
        - Nasal resonance in spectrum
        - Duration > 0.15 seconds
        - Specific spectral envelope shape
        """
        if len(audio) < self.sample_rate * 0.05:  # Too short
            return {'detected': False, 'confidence': 0.0, 'duration': 0.0}

        # Calculate spectral features
        spec = np.abs(librosa.stft(audio))
        spec_mean = np.mean(spec, axis=1)

        # Nasal sounds have energy in lower frequency bands
        nasal_ratio = np.sum(spec_mean[:10]) / np.sum(spec_mean)

        # Zero crossing rate (nasal sounds have lower ZCR)
        zcr = np.mean(librosa.feature.zero_crossing_rate(audio))

        # Duration
        duration = len(audio) / self.sample_rate

        # Detection criteria
        min_duration = 0.15
        has_duration = duration >= min_duration
        has_nasal_ratio = nasal_ratio > 0.3
        has_low_zcr = zcr < 0.15

        detected = has_duration and has_nasal_ratio and has_low_zcr

        # Calculate confidence
        confidence = 0.0
        if detected:
            duration_score = min(1.0, duration / 0.25)  # Ideal: 0.25s
            ratio_score = min(1.0, nasal_ratio / 0.5)
            zcr_score = 1.0 - min(1.0, zcr / 0.15)
            confidence = (duration_score + ratio_score + zcr_score) / 3.0

        return {
            'detected': detected,
            'confidence': round(confidence, 2),
            'duration': round(duration, 3),
            'nasal_ratio': round(nasal_ratio, 3),
            'zcr': round(zcr, 3)
        }

    def detect_madd(self, audio: np.ndarray, expected_count: int = 1) -> Dict[str, Any]:
        """
        Detect Madd (prolongation) in vowels.

        Signs:
        - Long vowel duration
        - Steady pitch
        - Formant stability
        """
        duration = len(audio) / self.sample_rate

        # Expected durations
        if expected_count == 1:  # Madd Asli
            min_duration, ideal_duration = 0.3, 0.4
            max_duration = 0.6
        elif expected_count == 2:  # Madd Wajib
            min_duration, ideal_duration = 0.5, 0.75
            max_duration = 1.2
        elif expected_count >= 3:  # Madd Jaiz
            min_duration, ideal_duration = 0.75, 1.5
            max_duration = 3.0
        else:
            min_duration, ideal_duration, max_duration = 0.3, 0.4, 0.6

        # Check if within acceptable range
        is_short = duration < min_duration
        is_long = duration > max_duration
        is_correct = min_duration <= duration <= max_duration

        # Calculate accuracy score
        if is_correct:
            # Closer to ideal is better
            deviation = abs(duration - ideal_duration)
            accuracy = max(0.7, 1.0 - (deviation / ideal_duration))
        elif is_short:
            # Penalize short madd more heavily
            accuracy = max(0.0, duration / min_duration) * 0.5
        else:  # is_long
            # Slight penalty for being too long
            accuracy = max(0.5, 1.0 - ((duration - max_duration) / max_duration))

        # Check pitch stability (steady pitch = good madd)
        pitches, magnitudes = librosa.piptrack(y=audio, sr=self.sample_rate)
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)

        pitch_stability = 0.5  # Default
        if len(pitch_values) > 2:
            pitch_std = np.std(pitch_values) / np.mean(pitch_values)
            pitch_stability = max(0.0, 1.0 - pitch_std)

        return {
            'duration': round(duration, 3),
            'expected_count': expected_count,
            'is_correct': is_correct,
            'is_short': is_short,
            'is_long': is_long,
            'accuracy': round(accuracy, 2),
            'pitch_stability': round(pitch_stability, 2)
        }

    def detect_qalqalah(self, audio: np.ndarray) -> Dict[str, Any]:
        """
        Detect Qalqalah (echo sound) in ق ط ب ج د.

        Signs:
        - Energy burst at end
        - Quick onset and offset
        - Spectral burst pattern
        """
        # Energy envelope
        frame_length = 2048
        energy = np.array([
            np.sum(audio[i:i+frame_length] ** 2)
            for i in range(0, len(audio) - frame_length, frame_length // 4)
        ])

        if len(energy) < 3:
            return {'detected': False, 'confidence': 0.0}

        # Look for energy burst pattern (rise and fall)
        energy_normalized = energy / (np.max(energy) + 1e-6)

        # Peak should be in last 30% of sound
        peak_idx = np.argmax(energy)
        peak_position = peak_idx / len(energy)

        # Check for quick rise
        if peak_idx > 0:
            rise_time = peak_idx / len(energy)
            quick_rise = rise_time < 0.5  # Peak in first half
        else:
            quick_rise = False

        # Check for burst (high energy peak relative to surrounding)
        if 0 < peak_idx < len(energy) - 1:
            peak_height = energy[peak_idx]
            surrounding_avg = (energy[peak_idx - 1] + energy[peak_idx + 1]) / 2
            burst_ratio = peak_height / (surrounding_avg + 1e-6)
            has_burst = burst_ratio > 1.5
        else:
            burst_ratio = 1.0
            has_burst = False

        # Detection criteria
        detected = has_burst or (peak_position > 0.6 and quick_rise)

        # Calculate confidence
        confidence = 0.0
        if detected:
            position_score = 1.0 - abs(peak_position - 0.7)  # Ideal: 70% through
            burst_score = min(1.0, burst_ratio / 2.0)
            confidence = (position_score + burst_score) / 2.0

        return {
            'detected': detected,
            'confidence': round(confidence, 2),
            'peak_position': round(peak_position, 2),
            'burst_ratio': round(burst_ratio, 2)
        }

    def detect_waqf(self, audio: np.ndarray, position: str = 'end') -> Dict[str, Any]:
        """
        Detect Waqf (stopping pause).

        Signs:
        - Silence at appropriate position
        - Duration > 0.5 seconds
        - Clean stop (no trailing sounds)
        """
        silence_threshold = 0.01
        min_silence_duration = 0.5

        # Find silent regions
        frame_length = 2048
        hop_length = 512

        frames = librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length)
        energy = np.sum(frames ** 2, axis=0)

        # Detect silent frames
        silent_frames = energy < silence_threshold

        # Find silence segments
        silence_segments = []
        in_silence = False
        silence_start = 0

        for i, is_silent in enumerate(silent_frames):
            time = i * hop_length / self.sample_rate

            if is_silent and not in_silence:
                silence_start = time
                in_silence = True
            elif not is_silent and in_silence:
                silence_duration = time - silence_start
                if silence_duration >= min_silence_duration:
                    silence_segments.append({
                        'start': silence_start,
                        'end': time,
                        'duration': silence_duration
                    })
                in_silence = False

        # Check for ending silence
        total_duration = len(audio) / self.sample_rate
        has_end_silence = False
        end_silence_duration = 0.0

        if silence_segments:
            last_silence = silence_segments[-1]
            if last_silence['end'] > total_duration * 0.8:  # In last 20%
                has_end_silence = True
                end_silence_duration = last_silence['duration']

        # Check for mid-sentence pauses (usually incorrect for short ayahs)
        mid_pauses = [
            s for s in silence_segments
            if s['start'] < total_duration * 0.7
        ]

        # Determine if waqf is correct
        if position == 'end':
            # Should have silence at end
            correct_waqf = has_end_silence and end_silence_duration >= min_silence_duration
            confidence = min(1.0, end_silence_duration / 1.0) if has_end_silence else 0.0
        else:
            # Mid-sentence waqf (check if appropriate)
            correct_waqf = len(mid_pauses) == 0
            confidence = 1.0 if correct_waqf else 0.5

        return {
            'detected': correct_waqf,
            'confidence': round(confidence, 2),
            'has_end_silence': has_end_silence,
            'end_silence_duration': round(end_silence_duration, 2),
            'mid_pause_count': len(mid_pauses),
            'total_silence_duration': round(sum(s['duration'] for s in silence_segments), 2)
        }


class MakhrajClassifier:
    """
    Classify articulation point (makhraj) using formant analysis.
    """

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

        # Formant ranges for each makhraj category
        self.makhraj_formants = {
            'al_halq': {
                'f1_range': (300, 600),
                'f2_range': (800, 1400),
                'f3_range': (2000, 3000),
                'name': 'Al-Halq (Throat)'
            },
            'al_lisan': {
                'f1_range': (400, 900),
                'f2_range': (1200, 2200),
                'f3_range': (2500, 3500),
                'name': 'Al-Lisaan (Tongue)'
            },
            'ash_shafatan': {
                'f1_range': (200, 500),
                'f2_range': (1500, 2800),
                'f3_range': (2800, 3800),
                'name': 'Ash-Shafatan (Lips)'
            },
            'al_khayshum': {
                'f1_range': (250, 450),
                'f2_range': (1000, 1800),
                'f3_range': (2200, 3200),
                'nasal_strength': 0.6,
                'name': 'Al-Khayshum (Nasal)'
            },
            'al_jawf': {
                'f1_range': (300, 700),
                'f2_range': (1000, 2000),
                'f3_range': (2500, 3500),
                'duration': 1.0,
                'name': 'Al-Jawf (Chest)'
            }
        }

    def classify(self, audio: np.ndarray, expected_makhraj: str) -> Dict[str, Any]:
        """
        Classify the makhraj of audio segment.
        """
        # Extract formants
        formants = self._estimate_formants(audio)

        # Find best matching makhraj
        best_match = None
        best_score = 0.0

        for makhraj, ranges in self.makhraj_formants.items():
            score = self._calculate_formant_score(formants, ranges)
            if score > best_score:
                best_score = score
                best_match = makhraj

        is_correct = best_match == expected_makhraj
        confidence = best_score

        return {
            'detected': best_match,
            'expected': expected_makhraj,
            'is_correct': is_correct,
            'confidence': round(confidence, 2),
            'formants': formants
        }

    def _estimate_formants(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Estimate formant frequencies F1, F2, F3.
        Simplified implementation using LPC.
        """
        # Pre-emphasis
        pre_emphasis = 0.97
        audio_emphasized = np.append(audio[0], audio[1:] - pre_emphasis * audio[:-1])

        # Use spectral peaks as formant approximation
        D = np.abs(librosa.stft(audio_emphasized, n_fft=2048))
        freqs = librosa.fft_frequencies(sr=self.sample_rate, n_fft=2048)

        # Find spectral peaks
        mean_spectrum = np.mean(D, axis=1)

        # Get top 3 peaks in reasonable formant ranges
        peaks, _ = find_peaks(mean_spectrum, height=np.max(mean_spectrum) * 0.1)

        # Filter peaks to formant frequency ranges
        formant_freqs = []
        for peak in peaks:
            freq = freqs[peak]
            if 200 < freq < 4000:  # Reasonable formant range
                formant_freqs.append((freq, mean_spectrum[peak]))

        # Sort by magnitude and take top 3
        formant_freqs.sort(key=lambda x: x[1], reverse=True)
        formant_freqs = formant_freqs[:3]

        # Extract F1, F2, F3 (pad if less than 3)
        f1 = formant_freqs[0][0] if len(formant_freqs) > 0 else 500
        f2 = formant_freqs[1][0] if len(formant_freqs) > 1 else 1500
        f3 = formant_freqs[2][0] if len(formant_freqs) > 2 else 2500

        return {
            'f1': float(f1),
            'f2': float(f2),
            'f3': float(f3)
        }

    def _calculate_formant_score(self, formants: Dict[str, float], ranges: Dict[str, Any]) -> float:
        """
        Calculate how well formants match expected ranges.
        """
        f1, f2, f3 = formants['f1'], formants['f2'], formants['f3']
        f1_range = ranges['f1_range']
        f2_range = ranges['f2_range']
        f3_range = ranges['f3_range']

        # Check if each formant is in range
        f1_in_range = f1_range[0] <= f1 <= f1_range[1]
        f2_in_range = f2_range[0] <= f2 <= f2_range[1]
        f3_in_range = f3_range[0] <= f3 <= f3_range[1]

        # Calculate score based on proximity to ideal
        def proximity_score(value, range_min, range_max):
            if range_min <= value <= range_max:
                return 1.0
            elif value < range_min:
                return max(0.0, 1.0 - (range_min - value) / range_min)
            else:
                return max(0.0, 1.0 - (value - range_max) / range_max)

        score = (
            proximity_score(f1, f1_range[0], f1_range[1]) * 0.4 +
            proximity_score(f2, f2_range[0], f2_range[1]) * 0.35 +
            proximity_score(f3, f3_range[0], f3_range[1]) * 0.25
        )

        return score


# Global instances
tajweed_detector = TajweedRuleDetector()
makhraj_classifier = MakhrajClassifier()

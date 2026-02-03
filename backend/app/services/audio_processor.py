import numpy as np
import librosa
import soundfile as sf
import tempfile
import os
from typing import Tuple, Dict, Any, List
from app.core.config import settings


class AudioProcessor:
    def __init__(self):
        self.sample_rate = settings.AUDIO_SAMPLE_RATE
        self.target_channels = settings.AUDIO_CHANNELS

    async def process_uploaded_audio(self, audio_bytes: bytes) -> Tuple[np.ndarray, int]:
        """
        Process uploaded audio file and convert to standard format.
        Returns: (audio_array, sample_rate)
        """
        temp_file = None
        try:
            # Detect format from bytes and use appropriate extension
            magic_bytes = audio_bytes[:4]
            suffix = '.webm'
            if magic_bytes[:3] == b'ID3' or magic_bytes[:2] == b'\xff\xfb':
                suffix = '.mp3'
            elif magic_bytes[:4] == b'RIFF':
                suffix = '.wav'
            elif magic_bytes[:4] == b'ftyp':
                suffix = '.mp4'

            # Create a temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(audio_bytes)
                temp_file_path = temp_file.name

            # Load audio using soundfile first (more reliable), then librosa
            try:
                audio, sr = sf.read(temp_file_path)
                # Convert to mono if stereo
                if len(audio.shape) > 1:
                    audio = np.mean(audio, axis=1)
                # Resample if needed
                if sr != self.sample_rate:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
                    sr = self.sample_rate
            except Exception:
                # Fallback to librosa
                audio, sr = librosa.load(temp_file_path, sr=self.sample_rate, mono=True)

            # Clean up temp file
            os.unlink(temp_file_path)

            # Normalize audio
            audio = self._normalize_audio(audio)

            # Basic noise reduction
            audio = self._reduce_noise(audio)

            return audio, sr

        except Exception as e:
            if temp_file and os.path.exists(temp_file.name):
                try:
                    os.unlink(temp_file.name)
                except:
                    pass
            raise ValueError(f"Audio processing error: {str(e)}")

    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to prevent clipping."""
        if len(audio) == 0:
            return audio

        # Peak normalization
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

        # RMS normalization to target level
        rms = np.sqrt(np.mean(audio ** 2))
        if rms > 0:
            target_rms = 0.2
            audio = audio * (target_rms / rms)

        # Clip to prevent exceeding [-1, 1]
        audio = np.clip(audio, -1.0, 1.0)

        return audio

    def _reduce_noise(self, audio: np.ndarray) -> np.ndarray:
        """
        Simple noise reduction using spectral gating.
        This is a basic implementation - production would use more advanced methods.
        """
        # Compute STFT
        stft = librosa.stft(audio)
        magnitude = np.abs(stft)
        phase = np.angle(stft)

        # Estimate noise from first few frames (assuming silence at start)
        noise_frames = 5
        noise_magnitude = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)

        # Create spectral gate (simple threshold)
        gate_threshold = 2.0
        mask = magnitude > (noise_magnitude * gate_threshold)

        # Apply mask
        clean_magnitude = magnitude * mask

        # Reconstruct signal
        clean_stft = clean_magnitude * np.exp(1j * phase)
        clean_audio = librosa.istft(clean_stft)

        return clean_audio

    def extract_features(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """
        Extract audio features for tajweed evaluation.
        """
        features = {}

        # Duration
        features['duration'] = len(audio) / sr

        # MFCC features (13 coefficients)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        features['mfcc'] = {
            'mean': np.mean(mfcc, axis=1).tolist(),
            'std': np.std(mfcc, axis=1).tolist(),
            'delta_mean': np.mean(librosa.feature.delta(mfcc), axis=1).tolist()
        }

        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        features['spectral_centroid'] = {
            'mean': float(np.mean(spectral_centroids)),
            'std': float(np.std(spectral_centroids))
        }

        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
        features['spectral_rolloff'] = {
            'mean': float(np.mean(spectral_rolloff)),
            'std': float(np.std(spectral_rolloff))
        }

        # Zero crossing rate (for distinguishing consonants/vowels)
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        features['zero_crossing_rate'] = {
            'mean': float(np.mean(zcr)),
            'std': float(np.std(zcr))
        }

        # Formants (using LPC approximation)
        formants = self._estimate_formants(audio, sr)
        features['formants'] = formants

        # Energy profile
        frame_length = 2048
        energy = np.array([
            np.sum(audio[i:i+frame_length] ** 2)
            for i in range(0, len(audio) - frame_length, frame_length)
        ])
        features['energy'] = {
            'mean': float(np.mean(energy)),
            'std': float(np.std(energy)),
            'profile': energy.tolist()
        }

        # Silence detection (for Waqf)
        silence_segments = self._detect_silence(audio, sr)
        features['silence_segments'] = silence_segments

        return features

    def _estimate_formants(self, audio: np.ndarray, sr: int) -> Dict[str, List[float]]:
        """
        Estimate formants F1, F2, F3 using LPC analysis.
        Note: This is a simplified estimation. Accurate formant extraction
        requires specialized signal processing.
        """
        # Pre-emphasis
        pre_emphasis = 0.97
        audio_emphasized = np.append(audio[0], audio[1:] - pre_emphasis * audio[:-1])

        # LPC analysis (simple implementation)
        # In production, use specialized libraries like pyworld orPraat-parselmouth
        try:
            from scipy.signal import lfilter
            # Very rough formant estimation from spectral peaks
            D = np.abs(librosa.stft(audio_emphasized, n_fft=2048))
            freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

            # Find spectral peaks (very simplified)
            formant_estimates = []
            for frame in D.T:
                peaks = []
                for i in range(1, len(frame) - 1):
                    if frame[i] > frame[i-1] and frame[i] > frame[i+1]:
                        if frame[i] > np.max(frame) * 0.1:  # Threshold
                            peaks.append(freqs[i])

                # Sort and take top 3 as formant candidates
                peaks = sorted(peaks)[:3]
                if len(peaks) < 3:
                    peaks = peaks + [0] * (3 - len(peaks))
                formant_estimates.append(peaks[:3])

            formant_estimates = np.array(formant_estimates)

            return {
                'f1_mean': float(np.mean([f[0] for f in formant_estimates if f[0] > 0])),
                'f2_mean': float(np.mean([f[1] for f in formant_estimates if f[1] > 0])),
                'f3_mean': float(np.mean([f[2] for f in formant_estimates if f[2] > 0])),
            }

        except Exception:
            # Fallback if formant extraction fails
            return {
                'f1_mean': 500.0,
                'f2_mean': 1500.0,
                'f3_mean': 2500.0,
            }

    def _detect_silence(self, audio: np.ndarray, sr: int,
                       min_silence_duration: float = 0.5) -> List[Dict[str, float]]:
        """
        Detect silence segments in audio (for Waqf detection).
        """
        frame_length = int(0.025 * sr)  # 25ms frames
        hop_length = int(0.010 * sr)    # 10ms hop

        # Compute energy per frame
        frames = librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length)
        energy = np.sum(frames ** 2, axis=0)

        # Energy threshold (dynamic based on median)
        threshold = np.median(energy) * 0.1

        # Find silent frames
        silent_frames = energy < threshold

        # Convert frame indices to time
        silent_segments = []
        in_silence = False
        silence_start = 0

        for i, is_silent in enumerate(silent_frames):
            time = i * hop_length / sr

            if is_silent and not in_silence:
                silence_start = time
                in_silence = True
            elif not is_silent and in_silence:
                silence_duration = time - silence_start
                if silence_duration >= min_silence_duration:
                    silent_segments.append({
                        'start': silence_start,
                        'end': time,
                        'duration': silence_duration
                    })
                in_silence = False

        # Handle case where audio ends in silence
        if in_silence:
            silence_duration = len(audio) / sr - silence_start
            if silence_duration >= min_silence_duration:
                silent_segments.append({
                    'start': silence_start,
                    'end': len(audio) / sr,
                    'duration': silence_duration
                })

        return silent_segments

    def analyze_letter_segments(self, audio: np.ndarray, sr: int,
                                expected_letter_count: int) -> List[Dict[str, Any]]:
        """
        Segment audio into potential letter regions.
        This is a simplified approach - production would use forced alignment.
        """
        # Onset detection (find letter boundaries)
        onset_frames = librosa.onset.onset_detect(
            y=audio,
            sr=sr,
            hop_length=512,
            backtrack=True
        )

        # Convert to time
        onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=512)

        # Create segments
        segments = []
        for i in range(len(onset_times)):
            start_time = onset_times[i]
            end_time = onset_times[i + 1] if i + 1 < len(onset_times) else len(audio) / sr

            # Extract features for this segment
            segment_audio = audio[int(start_time * sr):int(end_time * sr)]

            if len(segment_audio) > 0:
                segment_features = {
                    'index': i,
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration': end_time - start_time,
                    'mfcc_mean': np.mean(librosa.feature.mfcc(y=segment_audio, sr=sr, n_mfcc=13), axis=1).tolist(),
                    'energy': float(np.sum(segment_audio ** 2))
                }
                segments.append(segment_features)

        return segments


# Global instance
audio_processor = AudioProcessor()

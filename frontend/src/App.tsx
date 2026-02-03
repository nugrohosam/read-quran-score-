import React, { useState, useEffect } from 'react';
import { AudioRecorder } from './components/AudioRecorder';
import { AyahDisplay } from './components/AyahDisplay';
import { Results } from './components/Results';
import evaluationApi from './services/api';
import { SurahInfo, AyahInfo, EvaluationResult } from './types';

function App() {
  const [surah, setSurah] = useState<SurahInfo | null>(null);
  const [selectedAyah, setSelectedAyah] = useState<AyahInfo | null>(null);
  const [audioBlob, setAudioBlob] = useState<Blob | null>(null);
  const [audioDuration, setAudioDuration] = useState<number>(0);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<EvaluationResult | null>(null);

  // Load surah data on mount
  useEffect(() => {
    loadSurah();
  }, []);

  const loadSurah = async () => {
    try {
      setIsLoading(true);
      const data = await evaluationApi.getSurah(1); // Load Al-Fatiha
      setSurah(data);
      if (data.ayahs.length > 0) {
        setSelectedAyah(data.ayahs[0]);
      }
    } catch (err) {
      console.error('Error loading surah:', err);
      setError('Failed to load surah data. Please ensure the backend is running.');
    } finally {
      setIsLoading(false);
    }
  };

  const handleRecordingComplete = (blob: Blob, duration: number) => {
    setAudioBlob(blob);
    setAudioDuration(duration);
    setResult(null);
    setError(null);
  };

  const handleEvaluate = async () => {
    if (!audioBlob || !selectedAyah) {
      setError('Please record audio and select an ayah first.');
      return;
    }

    try {
      setIsLoading(true);
      setError(null);

      // Convert blob to file with proper extension
      const extension = audioBlob.type.includes('webm') ? 'webm' : 'm4a';
      const file = new File([audioBlob], `recording.${extension}`, { type: audioBlob.type });

      const evaluationResult = await evaluationApi.evaluateAudio(
        file,
        1, // Surah 1 (Al-Fatiha)
        selectedAyah.ayah
      );

      setResult(evaluationResult);
    } catch (err: any) {
      console.error('Evaluation error:', err);
      setError(
        err.response?.data?.detail || 'Failed to evaluate audio. Please try again.'
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleReset = () => {
    setAudioBlob(null);
    setAudioDuration(0);
    setResult(null);
    setError(null);
  };

  if (isLoading && !surah) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-green-50 to-blue-50 flex items-center justify-center">
        <div className="text-center">
          <div className="animate-spin rounded-full h-16 w-16 border-b-2 border-green-600 mx-auto mb-4"></div>
          <p className="text-gray-600">Loading...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-green-50 to-blue-50 py-8 px-4">
      <div className="max-w-6xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">
            Quran Recitation Evaluation
          </h1>
          <p className="text-gray-600">
            AI-Powered Tajwid & Makhraj Analysis (PyTorch CNN+BiLSTM)
          </p>
          {surah && (
            <div className="mt-4 inline-block bg-white rounded-lg shadow-md px-6 py-3">
              <h2 className="text-2xl font-arabic text-gray-800">
                {surah.name_arabic}
              </h2>
              <p className="text-sm text-gray-600">{surah.name}</p>
            </div>
          )}
        </div>

        {/* Error Message */}
        {error && (
          <div className="mb-6 bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg">
            <div className="flex items-center">
              <svg
                className="w-5 h-5 mr-2"
                fill="currentColor"
                viewBox="0 0 20 20"
              >
                <path
                  fillRule="evenodd"
                  d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z"
                  clipRule="evenodd"
                />
              </svg>
              <span>{error}</span>
            </div>
          </div>
        )}

        {/* ML Model Info */}
        <div className="mb-6 bg-green-50 border border-green-200 text-green-800 px-4 py-3 rounded-lg">
          <div className="flex items-start">
            <svg
              className="w-5 h-5 mr-2 mt-0.5 flex-shrink-0"
              fill="currentColor"
              viewBox="0 0 20 20"
            >
              <path
                fillRule="evenodd"
                d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z"
                clipRule="evenodd"
              />
            </svg>
            <div>
              <p className="font-semibold">✨ PyTorch ML Model Active</p>
              <p className="text-sm mt-1">
                This system uses a <strong>CNN+BiLSTM deep learning model</strong> trained on Quranic recitation data.
                It analyzes <strong>phonemes, tajweed rules, makhraj (articulation points), and madd duration</strong>.
                The model has 3.7M parameters and provides real-time feedback on your recitation.
              </p>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Left Column - Recording & Ayah Selection */}
          <div className="space-y-6">
            {/* Audio Recorder */}
            <AudioRecorder
              onRecordingComplete={handleRecordingComplete}
              isDisabled={isLoading}
            />

            {/* Evaluate Button */}
            {audioBlob && !result && (
              <div className="bg-white rounded-lg shadow-md p-6">
                <button
                  onClick={handleEvaluate}
                  disabled={isLoading || !selectedAyah}
                  className="w-full px-6 py-3 bg-green-600 text-white rounded-lg font-semibold hover:bg-green-700 disabled:bg-gray-300 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
                >
                  {isLoading ? (
                    <>
                      <div className="animate-spin rounded-full h-5 w-5 border-b-2 border-white"></div>
                      Evaluating...
                    </>
                  ) : (
                    <>
                      <svg
                        className="w-5 h-5"
                        fill="currentColor"
                        viewBox="0 0 20 20"
                      >
                        <path
                          fillRule="evenodd"
                          d="M6.267 3.455a3.066 3.066 0 001.745-.723 3.066 3.066 0 013.976 0 3.066 3.066 0 001.745.723 3.066 3.066 0 012.812 2.812c.051.643.304 1.254.723 1.745a3.066 3.066 0 010 3.976 3.066 3.066 0 00-.723 1.745 3.066 3.066 0 01-2.812 2.812 3.066 3.066 0 00-1.745.723 3.066 3.066 0 01-3.976 0 3.066 3.066 0 00-1.745-.723 3.066 3.066 0 01-2.812-2.812 3.066 3.066 0 00-.723-1.745 3.066 3.066 0 010-3.976 3.066 3.066 0 00.723-1.745 3.066 3.066 0 012.812-2.812zm7.44 5.252a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z"
                          clipRule="evenodd"
                        />
                      </svg>
                      Evaluate Recitation
                    </>
                  )}
                </button>

                <button
                  onClick={handleReset}
                  className="w-full mt-3 px-6 py-2 bg-gray-200 text-gray-700 rounded-lg font-medium hover:bg-gray-300 transition-colors"
                >
                  Reset
                </button>
              </div>
            )}

            {/* Ayah Selection */}
            {surah && (
              <div className="bg-white rounded-lg shadow-md p-6">
                <h3 className="text-lg font-semibold text-gray-800 mb-4">
                  Select Ayah to Recite
                </h3>
                <div className="space-y-3 max-h-96 overflow-y-auto">
                  {surah.ayahs.map((ayah) => (
                    <AyahDisplay
                      key={ayah.ayah}
                      ayah={ayah}
                      isSelected={selectedAyah?.ayah === ayah.ayah}
                      onSelect={() => setSelectedAyah(ayah)}
                    />
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Right Column - Results */}
          <div>
            {result ? (
              <Results result={result} />
            ) : (
              <div className="bg-white rounded-lg shadow-md p-6">
                <div className="text-center py-12">
                  <svg
                    className="w-16 h-16 mx-auto text-gray-400 mb-4"
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M9.75 17L9 20l-1 1h8l-1-1-.75-3M3 13h18M5 17h14a2 2 0 002-2V5a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z"
                    />
                  </svg>
                  <h3 className="text-lg font-semibold text-gray-700 mb-2">
                    Ready to Evaluate
                  </h3>
                  <p className="text-gray-500 text-sm">
                    The ML model will analyze your recitation for phoneme accuracy, tajweed rules, makhraj, and madd duration.
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Footer */}
        <div className="mt-8 text-center text-sm text-gray-500">
          <p>Quran Recitation Tajwid & Mahraj Evaluation System</p>
          <p className="mt-1">PyTorch CNN+BiLSTM Model - Surah Al-Fatiha Demo</p>
        </div>
      </div>
    </div>
  );
}

export default App;

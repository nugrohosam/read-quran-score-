import React from 'react';
import { EvaluationResult } from '../types';

interface ResultsProps {
  result: EvaluationResult;
}

const SCORE_CIRCLE_RADIUS = 45;
const SCORE_CIRCLE_CIRCUMFERENCE = 2 * Math.PI * SCORE_CIRCLE_RADIUS;

export const Results: React.FC<ResultsProps> = ({ result }) => {
  const getScoreColor = (score: number): string => {
    if (score >= 90) return '#2ecc71'; // Green
    if (score >= 70) return '#f39c12'; // Orange
    return '#e74c3c'; // Red
  };

  const getScoreLabel = (score: number): string => {
    if (score >= 90) return 'Excellent';
    if (score >= 80) return 'Very Good';
    if (score >= 70) return 'Good';
    if (score >= 60) return 'Fair';
    return 'Needs Improvement';
  };

  const strokeDashoffset =
    SCORE_CIRCLE_CIRCUMFERENCE -
    (result.final_score / 100) * SCORE_CIRCLE_CIRCUMFERENCE;

  return (
    <div className="bg-white rounded-lg shadow-md p-6">
      <h2 className="text-2xl font-bold text-gray-800 mb-6">Evaluation Results</h2>

      {/* Overall Score */}
      <div className="flex flex-col items-center mb-8">
        <div className="relative">
          <svg
            width="200"
            height="200"
            className="transform -rotate-90"
          >
            {/* Background circle */}
            <circle
              cx="100"
              cy="100"
              r={SCORE_CIRCLE_RADIUS}
              stroke="#e5e7eb"
              strokeWidth="10"
              fill="none"
            />
            {/* Score circle */}
            <circle
              cx="100"
              cy="100"
              r={SCORE_CIRCLE_RADIUS}
              stroke={getScoreColor(result.final_score)}
              strokeWidth="10"
              fill="none"
              strokeLinecap="round"
              strokeDasharray={SCORE_CIRCLE_CIRCUMFERENCE}
              strokeDashoffset={strokeDashoffset}
              className="score-circle"
              style={{
                transition: 'stroke-dashoffset 1s ease-out',
              }}
            />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span
              className="text-5xl font-bold"
              style={{ color: getScoreColor(result.final_score) }}
            >
              {result.final_score.toFixed(1)}
            </span>
            <span className="text-sm text-gray-500 mt-1">out of 100</span>
          </div>
        </div>
        <div className="mt-4 text-center">
          <span
            className={`text-lg font-semibold ${
              result.final_score >= 70
                ? 'text-green-600'
                : 'text-orange-600'
            }`}
          >
            {getScoreLabel(result.final_score)}
          </span>
        </div>
      </div>

      {/* Score Breakdown */}
      <div className="mb-8">
        <h3 className="text-lg font-semibold text-gray-700 mb-4">
          Score Breakdown
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {/* Letter Accuracy */}
          <ScoreBar
            label="Letter Accuracy"
            score={result.breakdown.letter_accuracy * 100}
            color="#3498db"
          />

          {/* Makhraj */}
          <ScoreBar
            label="Makhraj"
            score={result.breakdown.mahraj * 100}
            color="#9b59b6"
          />

          {/* Tajweed */}
          <ScoreBar
            label="Tajweed Rules"
            score={result.breakdown.tajweed * 100}
            color="#2ecc71"
          />

          {/* Madd */}
          <ScoreBar
            label="Madd Duration"
            score={result.breakdown.madd * 100}
            color="#e67e22"
          />

          {/* Waqf */}
          <ScoreBar
            label="Waqf (Stops)"
            score={result.breakdown.waqf * 100}
            color="#e74c3c"
          />
        </div>
      </div>

      {/* Audio Duration */}
      <div className="mb-8 p-4 bg-gray-50 rounded-lg">
        <div className="flex items-center justify-between">
          <span className="text-gray-600">Audio Duration:</span>
          <span className="font-semibold text-gray-800">
            {result.audio_duration.toFixed(2)} seconds
          </span>
        </div>
      </div>

      {/* Letter-by-Letter Analysis */}
      <div>
        <h3 className="text-lg font-semibold text-gray-700 mb-4">
          Letter Analysis
        </h3>
        <div className="space-y-2 max-h-96 overflow-y-auto">
          {result.letters.map((letter) => (
            <LetterAnalysis key={letter.index} letter={letter} />
          ))}
        </div>
      </div>
    </div>
  );
};

interface ScoreBarProps {
  label: string;
  score: number;
  color: string;
}

const ScoreBar: React.FC<ScoreBarProps> = ({ label, score, color }) => {
  return (
    <div className="bg-gray-50 rounded-lg p-4">
      <div className="flex justify-between items-center mb-2">
        <span className="text-sm font-medium text-gray-700">{label}</span>
        <span
          className="text-sm font-bold"
          style={{ color }}
        >
          {score.toFixed(1)}%
        </span>
      </div>
      <div className="w-full bg-gray-200 rounded-full h-2">
        <div
          className="h-2 rounded-full transition-all duration-1000"
          style={{
            width: `${score}%`,
            backgroundColor: color,
          }}
        />
      </div>
    </div>
  );
};

interface LetterAnalysisProps {
  letter: {
    char: string;
    index: number;
    expected: any;
    actual: any;
    score: number;
    issues: string[];
  };
}

const LetterAnalysis: React.FC<LetterAnalysisProps> = ({ letter }) => {
  const getScoreIcon = (score: number) => {
    if (score >= 0.9) return '✓';
    if (score >= 0.7) return '~';
    return '✗';
  };

  const getScoreBgColor = (score: number): string => {
    if (score >= 0.9) return 'bg-green-50 border-green-200';
    if (score >= 0.7) return 'bg-yellow-50 border-yellow-200';
    return 'bg-red-50 border-red-200';
  };

  return (
    <div
      className={`p-3 rounded-lg border ${getScoreBgColor(letter.score)}`}
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <span
            className={`text-2xl font-arabic ${
              letter.score >= 0.9
                ? 'text-green-600'
                : letter.score >= 0.7
                ? 'text-yellow-600'
                : 'text-red-600'
            }`}
          >
            {getScoreIcon(letter.score)}
          </span>
          <span className="text-2xl font-arabic">{letter.char}</span>
          <div className="text-sm text-gray-600">
            <div>
              <span className="font-semibold">Expected:</span>{' '}
              {letter.expected.makhraj || 'N/A'}
            </div>
            <div>
              <span className="font-semibold">Detected:</span>{' '}
              {letter.actual.makhraj || 'N/A'}
            </div>
          </div>
        </div>
        <div className="text-right">
          <div className="text-sm font-semibold text-gray-700">
            {(letter.score * 100).toFixed(0)}%
          </div>
          {letter.actual.confidence && (
            <div className="text-xs text-gray-500">
              conf: {(letter.actual.confidence * 100).toFixed(0)}%
            </div>
          )}
        </div>
      </div>

      {letter.issues.length > 0 && (
        <div className="mt-2 text-sm text-red-600">
          {letter.issues.map((issue, idx) => (
            <div key={idx}>• {issue}</div>
          ))}
        </div>
      )}

      {letter.expected.tajweed && letter.expected.tajweed.length > 0 && (
        <div className="mt-2 text-xs text-gray-500">
          <span className="font-semibold">Tajweed:</span>{' '}
          {letter.expected.tajweed.join(', ')}
        </div>
      )}
    </div>
  );
};

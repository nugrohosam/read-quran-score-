import React from 'react';
import { AyahInfo } from '../types';

interface AyahDisplayProps {
  ayah: AyahInfo;
  isSelected: boolean;
  onSelect: () => void;
}

const TAJWEED_COLORS: Record<string, string> = {
  ghunnah: '#3498db',
  madd: '#e67e22',
  qalqalah: '#f39c12',
  tafkheem: '#c0392b',
  tarqiq: '#7f8c8d',
  ikhfa: '#2ecc71',
  idgham: '#e74c3c',
  iqlab: '#9b59b6',
};

export const AyahDisplay: React.FC<AyahDisplayProps> = ({
  ayah,
  isSelected,
  onSelect,
}) => {
  const renderTextWithTajweed = () => {
    return ayah.letters.map((letter) => {
      const hasTajweed = letter.tajweed && letter.tajweed.length > 0;
      const primaryColor = hasTajweed
        ? TAJWEED_COLORS[letter.tajweed[0]]
        : 'inherit';

      return (
        <span
          key={`${letter.index}-${letter.char}`}
          style={{
            color: primaryColor,
            fontWeight: hasTajweed ? '600' : '400',
          }}
          title={hasTajweed ? letter.tajweed.join(', ') : letter.makhraj || ''}
        >
          {letter.char}
        </span>
      );
    });
  };

  const getTajweedLegend = () => {
    const allRules = new Set<string>();
    ayah.letters.forEach((letter) => {
      letter.tajweed.forEach((rule) => allRules.add(rule));
    });

    return Array.from(allRules).map((rule) => ({
      name: rule,
      color: TAJWEED_COLORS[rule] || '#666',
    }));
  };

  return (
    <div
      className={`bg-white rounded-lg shadow-md p-6 cursor-pointer transition-all ${
        isSelected ? 'ring-2 ring-blue-500 shadow-lg' : 'hover:shadow-lg'
      }`}
      onClick={onSelect}
    >
      {/* Ayah Header */}
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-3">
          <div
            className={`w-10 h-10 rounded-full flex items-center justify-center font-bold ${
              isSelected
                ? 'bg-blue-500 text-white'
                : 'bg-gray-200 text-gray-700'
            }`}
          >
            {ayah.ayah}
          </div>
          <span className="text-sm text-gray-500">Ayah {ayah.ayah}</span>
        </div>

        {isSelected && (
          <span className="text-sm text-blue-500 font-semibold">
            Selected
          </span>
        )}
      </div>

      {/* Arabic Text */}
      <div className="arabic-text mb-6 p-4 bg-gray-50 rounded-lg">
        {renderTextWithTajweed()}
      </div>

      {/* Tajweed Legend */}
      {isSelected && getTajweedLegend().length > 0 && (
        <div className="border-t pt-4">
          <h4 className="text-sm font-semibold text-gray-700 mb-2">
            Tajweed Rules:
          </h4>
          <div className="flex flex-wrap gap-2">
            {getTajweedLegend().map((rule) => (
              <div
                key={rule.name}
                className="flex items-center gap-1 px-3 py-1 rounded-full text-sm"
                style={{
                  backgroundColor: `${rule.color}20`,
                  border: `1px solid ${rule.color}`,
                }}
              >
                <span
                  className="w-2 h-2 rounded-full"
                  style={{ backgroundColor: rule.color }}
                />
                <span
                  className="capitalize"
                  style={{ color: rule.color }}
                >
                  {rule.name}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Letter Details (Expanded View) */}
      {isSelected && (
        <details className="mt-4 border-t pt-4">
          <summary className="cursor-pointer text-sm font-semibold text-gray-700 mb-2">
            Letter Details
          </summary>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2 mt-2 text-sm">
            {ayah.letters
              .filter((letter) => letter.makhraj !== null)
              .map((letter) => (
                <div
                  key={letter.index}
                  className="bg-gray-50 p-2 rounded border border-gray-200"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-2xl font-arabic">
                      {letter.char}
                    </span>
                    <span className="text-xs text-gray-500">
                      #{letter.index}
                    </span>
                  </div>
                  <div className="mt-1 text-xs text-gray-600">
                    <div>
                      <span className="font-semibold">Makhraj:</span>{' '}
                      {letter.makhraj}
                    </div>
                    {letter.tajweed.length > 0 && (
                      <div>
                        <span className="font-semibold">Tajweed:</span>{' '}
                        {letter.tajweed.join(', ')}
                      </div>
                    )}
                  </div>
                </div>
              ))}
          </div>
        </details>
      )}
    </div>
  );
};

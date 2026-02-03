// API Response Types

export interface TajweedRule {
  name: string;
  description: string;
  duration_min?: number;
  duration_max?: number;
  intensity_min?: number;
  letters?: string[];
  count?: number;
  color: string;
}

export interface LetterInfo {
  char: string;
  index: number;
  tajweed: string[];
  makhraj: string | null;
}

export interface AyahInfo {
  ayah: number;
  text: string;
  letters: LetterInfo[];
}

export interface SurahInfo {
  id: number;
  name: string;
  name_arabic: string;
  ayahs: AyahInfo[];
}

export interface LetterScore {
  char: string;
  index: number;
  expected: {
    char: string;
    makhraj: string;
    tajweed: string[];
  };
  actual: {
    makhraj: string;
    tajweed: string[];
    confidence: number;
  };
  score: number;
  issues: string[];
}

export interface EvaluationBreakdown {
  letter_accuracy: number;
  mahraj: number;
  tajweed: number;
  madd: number;
  waqf: number;
}

export interface EvaluationResult {
  ayah: string;
  surah: number;
  ayah_num: number;
  final_score: number;
  breakdown: EvaluationBreakdown;
  letters: LetterScore[];
  audio_duration: number;
  detected_features: {
    duration: number;
    mfcc: any;
    spectral_centroid: any;
    spectral_rolloff: any;
    zero_crossing_rate: any;
    formants: any;
    energy: any;
    silence_segments: Array<{
      start: number;
      end: number;
      duration: number;
    }>;
  };
}

export interface SurahSummary {
  id: number;
  name: string;
  name_arabic: string;
  ayah_count: number;
}

export interface SurahListResponse {
  count: number;
  surahs: SurahSummary[];
}

// App State Types

export interface RecordingState {
  isRecording: boolean;
  audioBlob: Blob | null;
  audioUrl: string | null;
  duration: number;
  mimeType?: string;
}

export interface EvaluationState {
  isEvaluating: boolean;
  result: EvaluationResult | null;
  error: string | null;
}

export type TajweedColor =
  | 'ghunnah'
  | 'madd'
  | 'qalqalah'
  | 'tafkheem'
  | 'tarqiq'
  | 'ikhfa'
  | 'idgham'
  | 'iqlab';

import axios from 'axios';
import {
  SurahInfo,
  EvaluationResult,
  SurahListResponse,
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'multipart/form-data',
  },
});

export const evaluationApi = {
  /**
   * Evaluate recitation audio
   */
  async evaluateAudio(
    audioFile: File,
    surah: number,
    ayah: number
  ): Promise<EvaluationResult> {
    const formData = new FormData();
    formData.append('audio', audioFile);
    formData.append('surah', surah.toString());
    formData.append('ayah', ayah.toString());

    const response = await api.post<EvaluationResult>('/evaluate', formData);
    return response.data;
  },

  /**
   * Get surah details with tajweed rules
   */
  async getSurah(surahId: number): Promise<SurahInfo> {
    const response = await api.get<SurahInfo>(`/surah/${surahId}`);
    return response.data;
  },

  /**
   * List all available surahs
   */
  async listSurahs(): Promise<SurahListResponse> {
    const response = await api.get<SurahListResponse>('/surah');
    return response.data;
  },

  /**
   * Health check
   */
  async healthCheck(): Promise<{ status: string; service: string; surahs_available: number }> {
    const response = await api.get('/health');
    return response.data;
  },
};

export default evaluationApi;

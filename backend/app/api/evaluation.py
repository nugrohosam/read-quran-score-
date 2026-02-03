from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional
import logging

from app.models.quran import EvaluationRequest, EvaluationResult, SurahInfo
from app.services.audio_processor import audio_processor
from app.services.tajweed_evaluator import tajweed_evaluator
from app.services.reference_loader import reference_loader

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/evaluate", response_model=EvaluationResult)
async def evaluate_recitation(
    audio: UploadFile = File(..., description="Audio file (WAV, MP3)"),
    surah: int = Form(1, description="Surah number"),
    ayah: int = Form(..., description="Ayah number")
):
    """
    Evaluate Quran recitation audio.

    Upload an audio file of Quran recitation and receive
    detailed scoring for tajweed, makhraj, madd, and waqf.
    """
    try:
        # Validate ayah exists
        if not reference_loader.validate_ayah_exists(surah, ayah):
            raise HTTPException(
                status_code=404,
                detail=f"Ayah {surah}:{ayah} not found in reference data"
            )

        # Read audio file
        audio_bytes = await audio.read()
        if len(audio_bytes) == 0:
            raise HTTPException(
                status_code=400,
                detail="Audio file is empty"
            )

        logger.info(f"Processing audio for {surah}:{ayah}, size: {len(audio_bytes)} bytes")

        # Process audio
        audio_array, sample_rate = await audio_processor.process_uploaded_audio(audio_bytes)

        # Extract features
        features = audio_processor.extract_features(audio_array, sample_rate)

        # Run evaluation
        result = tajweed_evaluator.evaluate(
            audio=audio_array,
            audio_features=features,
            surah_id=surah,
            ayah_num=ayah,
            audio_duration=features['duration']
        )

        logger.info(f"Evaluation complete for {surah}:{ayah}, score: {result.final_score}")

        return result

    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Evaluation error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Evaluation failed: {str(e)}"
        )


@router.get("/surah/{surah_id}", response_model=SurahInfo)
async def get_surah(surah_id: int):
    """
    Get surah text and tajweed rules.
    """
    surah_info = reference_loader.get_surah(surah_id)

    if not surah_info:
        raise HTTPException(
            status_code=404,
            detail=f"Surah {surah_id} not found"
        )

    return surah_info


@router.get("/surah")
async def list_surahs():
    """
    List available surahs.
    """
    surahs = reference_loader.surahs
    return {
        "count": len(surahs),
        "surahs": [
            {
                "id": sid,
                "name": surah.name,
                "name_arabic": surah.name_arabic,
                "ayah_count": len(surah.ayahs)
            }
            for sid, surah in sorted(surahs.items())
        ]
    }


@router.get("/health")
async def health_check():
    """
    Health check endpoint.
    """
    return {
        "status": "healthy",
        "service": "quran-evaluation-api",
        "surahs_available": len(reference_loader.surahs)
    }

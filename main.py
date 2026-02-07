import asyncio
import os
import shutil
import logging
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel


MODEL_SIZE = "medium"  
DEVICE = "cpu"  
COMPUTE_TYPE = "int8"  
MAX_CONCURRENT_JOBS = 2 

FILLER_WORDS = {"um", "uh", "er", "ah", "like", "hmm", "you know", "well", "so", "actually", "basically"}

app = FastAPI(title="Speaksense ML Service")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


model = None
semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_JOBS)


@app.on_event("startup")
def load_model():
    """Loads the ML model once on server start to save RAM."""
    global model
    logger.info(f"Loading Whisper Model ({MODEL_SIZE})...")
    try:
        model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
        logger.info("Model loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise e


def run_transcription(file_path: str):
    """
    Returns RAW transcription with ALL filler words, hesitations, and inaccuracies.
    """
    segments, info = model.transcribe(
        file_path,
        beam_size=5,
        word_timestamps=True,
        condition_on_previous_text=False,
        vad_filter=False
    )

    formatted_segments = []
    raw_full_text = ""
    all_words_data = []

    for segment in segments:
        segment_words = []
        segment_raw_text = ""

        if segment.words:
            for w in segment.words:
                
                raw_word = w.word
                
              
                clean_for_detection = raw_word.strip().lower()
                for punct in [",", ".", "!", "?", ";", ":", "-", "...", ".."]:
                    clean_for_detection = clean_for_detection.replace(punct, "")
                
                is_filler = clean_for_detection in FILLER_WORDS
                
                
                pause_before = 0.0
                if segment_words:
                    last_word_end = segment_words[-1]["end"]
                    pause_before = round(w.start - last_word_end, 2)
                
                word_data = {
                    "word": raw_word,
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                    "duration": round(w.end - w.start, 3),
                    "probability": round(w.probability, 4),
                    "confidence": "high" if w.probability > 0.8 else "medium" if w.probability > 0.5 else "low",
                    "is_filler": "true" if is_filler else "false",  
                    "pause_before": pause_before,
                    "is_hesitation": "true" if (pause_before > 0.8 or is_filler) else "false",  
                    "likely_mispronounced": "true" if w.probability < 0.4 else "false"  
                }
                
                segment_words.append(word_data)
                all_words_data.append(word_data)
                segment_raw_text += raw_word + " "

        formatted_segments.append({
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
            "duration": round(segment.end - segment.start, 3),
            "text": segment.text,  
            "words": segment_words,
            "filler_count": sum(1 for w in segment_words if w["is_filler"] == "true"),
            "hesitation_count": sum(1 for w in segment_words if w["is_hesitation"] == "true"),
            "mispronunciation_count": sum(1 for w in segment_words if w["likely_mispronounced"] == "true")
        })
        
        raw_full_text += segment.text + " "

    
    total_words = len(all_words_data)
    filler_count = sum(1 for w in all_words_data if w["is_filler"] == "true")
    hesitation_count = sum(1 for w in all_words_data if w["is_hesitation"] == "true")
    mispronunciation_count = sum(1 for w in all_words_data if w["likely_mispronounced"] == "true")

    return {
        "language": info.language,
        "language_probability": round(info.language_probability, 4),
        "duration": round(info.duration, 3),
        "raw_text": raw_full_text,  
        "segments": formatted_segments,
        "analysis": {
            "total_words": total_words,
            "filler_words": {
                "count": filler_count,
                "percentage": round((filler_count / total_words * 100), 2) if total_words > 0 else 0,
                "examples": [w["word"] for w in all_words_data if w["is_filler"] == "true"][:10]
            },
            "hesitations": {
                "count": hesitation_count,
                "percentage": round((hesitation_count / total_words * 100), 2) if total_words > 0 else 0
            },
            "potential_mispronunciations": {
                "count": mispronunciation_count,
                "percentage": round((mispronunciation_count / total_words * 100), 2) if total_words > 0 else 0
            },
            "speech_rate_wpm": round((total_words / (info.duration / 60)), 2) if info.duration > 0 else 0
        }
    }


@app.post("/transcribe")
async def transcribe_endpoint(file: UploadFile):
    """
    Endpoint that accepts audio, queues it if busy, and returns RAW analysis.
    """


    allowed_extensions = {".wav", ".mp3", ".m4a", ".webm", ".ogg"}
    file_ext = os.path.splitext(file.filename)[1].lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file format. Allowed: {allowed_extensions}")

 
    temp_filename = f"temp_{file.filename}"
    try:
        with open(temp_filename, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

       
        async with semaphore:
            logger.info(f"Starting RAW transcription for {file.filename}")

            result = await asyncio.get_event_loop().run_in_executor(
                executor,
                run_transcription,
                temp_filename
            )

        return JSONResponse(content=result)

    except Exception as e:
        logger.error(f"Error processing {file.filename}: {e}")
        logger.error(f"Error details:", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    finally:
       
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
            logger.info(f"Cleaned up {temp_filename}")


@app.get("/health")
async def health_check():
    """Simple health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": "true" if model is not None else "false", 
        "service": "Speaksense RAW Transcription"
    }
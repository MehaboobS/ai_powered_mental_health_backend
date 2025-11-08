from fastapi import FastAPI, HTTPException, UploadFile,File
from fastapi.responses import JSONResponse
from typing import Optional
from pydantic import BaseModel
import speech_recognition as sr
from pydub import AudioSegment
from .rag_pipline import RigPipeline
from .audio_emotion import AudioEmotionDetector
from .text_extractor_openai import extract_text_from_audio
import os
import tempfile
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
from pydub import AudioSegment
from .facial_expression_detector import FacialExpressionDetector
from .auth import router as auth_router
from . import models, database
from sqlalchemy.orm import Session


app = FastAPI(title="Mental Wellness AI Assistant")

# Allow all CORS origins (for testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can replace "*" with specific domains later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global instance of RAG pipeline
rag_pipeline = RigPipeline()
# Global instance of Audio Emotion Detector'
emotion_detector = AudioEmotionDetector()
# Global instance of Facial Expression Detector
facial_detector = FacialExpressionDetector()

# model creation at the database
models.Base.metadata.create_all(bind=database.engine)

class ChatRequest(BaseModel):
    question: Optional[str]=None;


# 🧩 Load the PDF when the backend starts
@app.on_event("startup")
def load_pdf_on_startup():
    pdf_path = r"app/utils/health.pdf"
    try:
        rag_pipeline.load_pdf(pdf_path)
        print("✅ Document successfully loaded on startup.")
    except Exception as e:
        print(f"❌ Failed to load document: {e}")


app.include_router(auth_router)

@app.post("/api/chat")
async def chat(chat: ChatRequest):
    print(f"Received question: {chat.question}")
    emotion = "neutral"
    answer = rag_pipeline.answer(chat.question, emotion)
    return {"emotion": emotion, "answer": answer}

@app.post("/api/chat_with_audio")
async def chat_with_audio(audio_file: UploadFile = File(...)):
    temp_audio_path = None
    converted_path = None

    try:
        # Save uploaded file to a temporary path
        suffix = os.path.splitext(audio_file.filename)[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
            temp_audio.write(await audio_file.read())
            temp_audio_path = temp_audio.name

        # -------- CONVERT TO WAV IF NOT WAV --------
        if suffix != ".wav":
            converted_path = temp_audio_path.replace(suffix, ".wav")
            try:
                # Convert using pydub (handles mp4, m4a, mp3, etc.)
                audio = AudioSegment.from_file(temp_audio_path)
                audio.export(converted_path, format="wav")
                print(f"Converted {suffix} -> WAV successfully")
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Audio conversion failed: {e}")

            wav_path = converted_path
        else:
            wav_path = temp_audio_path

        # -------- EMOTION DETECTION --------
        emotion = emotion_detector.predict_emotion(wav_path)
        print(f"Detected emotion: {emotion}")

        # -------- SPEECH TO TEXT --------
        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)

        try:
            query = recognizer.recognize_google(audio_data, language="en-IN")
        except sr.UnknownValueError:
            query = "Could not understand the audio"
        except sr.RequestError:
            query = "Speech Recognition service unavailable"

        print(f"Transcribed text: {query}")

        # -------- RAG PIPELINE RESPONSE --------
        answer = rag_pipeline.answer(query, emotion)

        return {
            "emotion": emotion,
            "transcription": query,
            "answer": answer
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {e}")

    finally:
        # Clean up temp files
        for path in [temp_audio_path, converted_path]:
            if path and os.path.exists(path):
                os.remove(path)


@app.post("/api/chat_with_video")
async def chat_with_video(video_file: UploadFile = File(...)):
    temp_video_path = None
    temp_audio_path = None
    try:
        # Save uploaded video
        suffix = os.path.splitext(video_file.filename)[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_video:
            temp_video.write(await video_file.read())
            temp_video_path = temp_video.name

        # --- Facial Expression Detection ---
        expression = facial_detector.analyze_video(temp_video_path)
        print(f"Detected facial expression: {expression}")

        # --- Extract Audio from Video ---
        audio = AudioSegment.from_file(temp_video_path)
        temp_audio_path = temp_video_path.replace(suffix, ".wav")
        audio.export(temp_audio_path, format="wav")

        # --- Audio Emotion Detection ---
        emotion = emotion_detector.predict_emotion(temp_audio_path)
        print(f"Detected emotion: {emotion}")

        # --- Speech to Text ---
        recognizer = sr.Recognizer()
        with sr.AudioFile(temp_audio_path) as source:
            audio_data = recognizer.record(source)

        try:
            query = recognizer.recognize_google(audio_data, language="en-IN")
        except sr.UnknownValueError:
            query = "Could not understand the speech"
        except sr.RequestError:
            query = "Speech Recognition service unavailable"

        print(f"Transcribed text: {query}")

        # --- Generate RAG Response ---
        answer = rag_pipeline.answer(query, emotion, expression)
        print("answer:",answer)
        answer_text = str(answer.content) if hasattr(answer, "content") else str(answer)
        return JSONResponse({
            "facial_expression": expression,
            "emotion": emotion,
            "transcription": query,
            "answer": answer_text
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing video: {e}")

    finally:
        for path in [temp_video_path, temp_audio_path]:
            if path and os.path.exists(path):
                os.remove(path)
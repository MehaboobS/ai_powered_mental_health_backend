from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
client = OpenAI()
def  extract_text_from_audio(audio_path: str) -> str:
    with open(audio_path, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            file=audio_file,
           model="gpt-4o-mini-transcribe",
            response_format="text"
        )
    return transcription.text
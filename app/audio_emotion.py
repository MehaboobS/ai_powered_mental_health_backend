import torch
import torchaudio
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

class AudioEmotionDetector:
    def __init__(self, model_name: str = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"):
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModelForAudioClassification.from_pretrained(model_name)
        self.model.eval()

    def predict_emotion(self, audio_path: str) -> str:
        # Load and resample audio to 16kHz (model requirement)
        speech_array, sampling_rate = torchaudio.load(audio_path)
        if sampling_rate != 16000:
            resampler = torchaudio.transforms.Resample(sampling_rate, 16000)
            speech_array = resampler(speech_array)
            sampling_rate = 16000

        # Extract features
        inputs = self.extractor(speech_array[0], sampling_rate=sampling_rate, return_tensors="pt")

        # Predict emotion
        with torch.no_grad():
            logits = self.model(**inputs).logits
            predicted_class_id = int(torch.argmax(logits, dim=-1))
            emotion = self.model.config.id2label[predicted_class_id]

        return emotion

import os
import io

class VoiceInput:
    """
    Sensor module for processing audio input bytes into text.
    Designed to integrate with Whisper or standard SpeechRecognition libraries.
    """
    def __init__(self):
        # We will attempt to use a local transcriber if available
        self.transcriber = None
        self._initialize_transcriber()
        
    def _initialize_transcriber(self):
        """Attempts to load a fast local Whisper model."""
        try:
            # For demonstration, we attempt to import speech_recognition
            # In a production environment, this could be a loaded Whisper model
            import speech_recognition as sr
            self.transcriber = sr.Recognizer()
        except ImportError:
            print("[VoiceInput] speech_recognition library not found. Voice transcription will be mocked.")
            
    def transcribe_audio(self, audio_bytes: bytes, file_format: str = "wav") -> str:
        """
        Transcribes raw audio bytes into text.
        """
        if not audio_bytes:
            return ""
            
        if self.transcriber:
            try:
                import speech_recognition as sr
                # Convert bytes to an AudioData instance
                with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
                    audio_data = self.transcriber.record(source)
                
                # Use standard Google speech recognition as a fallback fast transcriber
                # Ideally, this uses whisper locally.
                text = self.transcriber.recognize_google(audio_data)
                return text
            except Exception as e:
                print(f"[VoiceInput] Transcription error: {e}")
                return "[Error decoding audio]"
        else:
            return "[Voice transcription requested, but no transcriber library is installed.]"

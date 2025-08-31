"""
Azure Speech Services Integration
Handles Speech-to-Text and Text-to-Speech using Azure Cognitive Services
"""

import os
import io
import logging
import asyncio
from typing import Optional, Tuple
import azure.cognitiveservices.speech as speechsdk
from ..config import AZURE_SPEECH_CONFIG

logger = logging.getLogger(__name__)

class AzureSpeechService:
    """Azure Speech Services wrapper for STT and TTS"""
    
    def __init__(self):
        self.speech_config = None
        self.speech_recognizer = None
        self.speech_synthesizer = None
        self._initialize_config()
    
    def _initialize_config(self):
        """Initialize Azure Speech SDK configuration"""
        try:
            self.speech_config = speechsdk.SpeechConfig(
                subscription=AZURE_SPEECH_CONFIG["subscription_key"],
                region=AZURE_SPEECH_CONFIG["region"]
            )
            
            # Configure speech recognition
            self.speech_config.speech_recognition_language = AZURE_SPEECH_CONFIG["language"]
            
            # Configure speech synthesis
            self.speech_config.speech_synthesis_voice_name = AZURE_SPEECH_CONFIG["voice"]
            
            logger.info("Azure Speech Services initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Azure Speech Services: {e}")
            raise
    
    def is_configured(self) -> bool:
        """Check if the service is properly configured"""
        return self.speech_config is not None
    
    async def transcribe_audio(self, audio_data: bytes, audio_format: str = "wav") -> Tuple[str, float]:
        """
        Convert audio to text using Azure Speech-to-Text
        
        Args:
            audio_data: Raw audio bytes
            audio_format: Audio format (wav, mp3, etc.)
            
        Returns:
            Tuple of (transcribed_text, confidence_score)
        """
        try:
            # Create audio config from bytes
            audio_stream = speechsdk.audio.PushAudioInputStream()
            audio_config = speechsdk.audio.AudioConfig(stream=audio_stream)
            
            # Create speech recognizer
            speech_recognizer = speechsdk.SpeechRecognizer(
                speech_config=self.speech_config,
                audio_config=audio_config
            )
            
            # Write audio data to stream
            audio_stream.write(audio_data)
            audio_stream.close()
            
            # Perform recognition
            result = speech_recognizer.recognize_once_async().get()
            
            # Process result
            if result.reason == speechsdk.ResultReason.RecognizedSpeech:
                confidence = self._extract_confidence(result)
                logger.info(f"Speech recognized: {result.text[:50]}...")
                return result.text, confidence
                
            elif result.reason == speechsdk.ResultReason.NoMatch:
                logger.warning("No speech could be recognized")
                return "", 0.0
                
            elif result.reason == speechsdk.ResultReason.Canceled:
                cancellation_details = result.cancellation_details
                logger.error(f"Speech recognition canceled: {cancellation_details.reason}")
                if cancellation_details.reason == speechsdk.CancellationReason.Error:
                    logger.error(f"Error details: {cancellation_details.error_details}")
                raise Exception(f"Speech recognition failed: {cancellation_details.error_details}")
            
            return "", 0.0
            
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            raise
    
    async def synthesize_speech(self, text: str, voice: Optional[str] = None) -> bytes:
        """
        Convert text to speech using Azure Text-to-Speech
        
        Args:
            text: Text to synthesize
            voice: Voice to use (optional, uses default if not specified)
            
        Returns:
            Audio data as bytes
        """
        try:
            # Create temporary speech config if voice is specified
            if voice:
                temp_config = speechsdk.SpeechConfig(
                    subscription=AZURE_SPEECH_CONFIG["subscription_key"],
                    region=AZURE_SPEECH_CONFIG["region"]
                )
                temp_config.speech_synthesis_voice_name = voice
                config_to_use = temp_config
            else:
                config_to_use = self.speech_config
            
            # Create synthesizer with audio output to memory
            audio_config = speechsdk.audio.AudioOutputConfig(use_default_speaker=False)
            synthesizer = speechsdk.SpeechSynthesizer(
                speech_config=config_to_use,
                audio_config=None  # This will output to memory
            )
            
            # Synthesize speech
            result = synthesizer.speak_text_async(text).get()
            
            # Process result
            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                logger.info(f"Speech synthesized successfully for text: {text[:50]}...")
                return result.audio_data
                
            elif result.reason == speechsdk.ResultReason.Canceled:
                cancellation_details = result.cancellation_details
                logger.error(f"Speech synthesis canceled: {cancellation_details.reason}")
                if cancellation_details.reason == speechsdk.CancellationReason.Error:
                    logger.error(f"Error details: {cancellation_details.error_details}")
                raise Exception(f"Speech synthesis failed: {cancellation_details.error_details}")
            
            raise Exception("Speech synthesis failed for unknown reason")
            
        except Exception as e:
            logger.error(f"Error synthesizing speech: {e}")
            raise
    
    async def synthesize_speech_ssml(self, ssml: str) -> bytes:
        """
        Convert SSML to speech using Azure Text-to-Speech
        
        Args:
            ssml: SSML content to synthesize
            
        Returns:
            Audio data as bytes
        """
        try:
            synthesizer = speechsdk.SpeechSynthesizer(
                speech_config=self.speech_config,
                audio_config=None
            )
            
            result = synthesizer.speak_ssml_async(ssml).get()
            
            if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                logger.info("SSML speech synthesized successfully")
                return result.audio_data
            else:
                raise Exception(f"SSML synthesis failed: {result.reason}")
                
        except Exception as e:
            logger.error(f"Error synthesizing SSML: {e}")
            raise
    
    def _extract_confidence(self, result) -> float:
        """Extract confidence score from speech recognition result"""
        try:
            # Azure Speech SDK doesn't directly provide confidence in the basic result
            # For now, return 1.0 if speech was recognized, 0.0 otherwise
            if result.reason == speechsdk.ResultReason.RecognizedSpeech:
                return 0.95  # High confidence for successful recognition
            return 0.0
        except Exception:
            return 0.0
    
    async def continuous_recognition(self, audio_stream, callback):
        """
        Perform continuous speech recognition (for real-time use)
        
        Args:
            audio_stream: Continuous audio stream
            callback: Function to call with recognition results
        """
        try:
            audio_config = speechsdk.audio.AudioConfig(stream=audio_stream)
            speech_recognizer = speechsdk.SpeechRecognizer(
                speech_config=self.speech_config,
                audio_config=audio_config
            )
            
            # Set up event handlers
            def recognized_handler(evt):
                if evt.result.text:
                    asyncio.create_task(callback(evt.result.text, 0.95))
            
            def recognizing_handler(evt):
                if evt.result.text:
                    asyncio.create_task(callback(evt.result.text, 0.5, partial=True))
            
            speech_recognizer.recognized.connect(recognized_handler)
            speech_recognizer.recognizing.connect(recognizing_handler)
            
            # Start continuous recognition
            speech_recognizer.start_continuous_recognition_async().get()
            
            logger.info("Continuous speech recognition started")
            
        except Exception as e:
            logger.error(f"Error in continuous recognition: {e}")
            raise
    
    def get_available_voices(self, language: str = "en-US") -> list:
        """
        Get list of available voices for a specific language
        
        Args:
            language: Language code (e.g., "en-US")
            
        Returns:
            List of available voice names
        """
        try:
            # This is a static list for common voices
            # In production, you might want to call the Azure API to get the full list
            voices = {
                "en-US": [
                    "en-US-AriaNeural",
                    "en-US-JennyNeural",
                    "en-US-GuyNeural",
                    "en-US-DavisNeural",
                    "en-US-AmberNeural",
                    "en-US-AnaNeural",
                    "en-US-BrandonNeural",
                    "en-US-ChristopherNeural",
                    "en-US-CoraNeural",
                    "en-US-ElizabethNeural"
                ],
                "en-GB": [
                    "en-GB-SoniaNeural",
                    "en-GB-RyanNeural",
                    "en-GB-LibbyNeural",
                    "en-GB-AbbiNeural",
                    "en-GB-BellaNeural"
                ],
                "es-US": [
                    "es-US-AlonsoNeural",
                    "es-US-PalomaNeural"
                ],
                "fr-FR": [
                    "fr-FR-DeniseNeural",
                    "fr-FR-HenriNeural",
                    "fr-FR-AlainNeural"
                ],
                "de-DE": [
                    "de-DE-KatjaNeural",
                    "de-DE-ConradNeural"
                ]
            }
            
            return voices.get(language, voices["en-US"])
            
        except Exception as e:
            logger.error(f"Error getting available voices: {e}")
            return ["en-US-AriaNeural"]  # Default fallback
    
    async def detect_language(self, audio_data: bytes) -> str:
        """
        Detect the language of spoken audio
        
        Args:
            audio_data: Raw audio bytes
            
        Returns:
            Detected language code
        """
        try:
            # Create auto-detect source language config
            auto_detect_source_language_config = speechsdk.languageconfig.AutoDetectSourceLanguageConfig(
                languages=["en-US", "es-US", "fr-FR", "de-DE", "it-IT"]
            )
            
            # Create audio config from bytes
            audio_stream = speechsdk.audio.PushAudioInputStream()
            audio_config = speechsdk.audio.AudioConfig(stream=audio_stream)
            
            # Create speech recognizer with language detection
            speech_recognizer = speechsdk.SpeechRecognizer(
                speech_config=self.speech_config,
                auto_detect_source_language_config=auto_detect_source_language_config,
                audio_config=audio_config
            )
            
            # Write audio data and recognize
            audio_stream.write(audio_data)
            audio_stream.close()
            
            result = speech_recognizer.recognize_once_async().get()
            
            if result.reason == speechsdk.ResultReason.RecognizedSpeech:
                # Get detected language from result properties
                detected_language = result.properties.get(
                    speechsdk.PropertyId.SpeechServiceConnection_AutoDetectSourceLanguageResult
                )
                logger.info(f"Detected language: {detected_language}")
                return detected_language or "en-US"
            
            return "en-US"  # Default fallback
            
        except Exception as e:
            logger.error(f"Error detecting language: {e}")
            return "en-US"  # Default fallback
    
    def create_ssml(self, text: str, voice: str, rate: str = "medium", pitch: str = "medium") -> str:
        """
        Create SSML (Speech Synthesis Markup Language) for advanced speech synthesis
        
        Args:
            text: Text to synthesize
            voice: Voice to use
            rate: Speech rate (x-slow, slow, medium, fast, x-fast)
            pitch: Speech pitch (x-low, low, medium, high, x-high)
            
        Returns:
            SSML string
        """
        ssml = f"""
        <speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">
            <voice name="{voice}">
                <prosody rate="{rate}" pitch="{pitch}">
                    {text}
                </prosody>
            </voice>
        </speak>
        """
        return ssml.strip()
    
    async def cleanup(self):
        """Cleanup resources"""
        try:
            if self.speech_recognizer:
                self.speech_recognizer = None
            if self.speech_synthesizer:
                self.speech_synthesizer = None
            logger.info("Azure Speech Service cleaned up successfully")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
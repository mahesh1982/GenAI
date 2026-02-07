# whisper.py

import openai
import os
from openai import AzureOpenAI

from dotenv import load_dotenv
# Function to transcribe customer audio complaints using the Whisper model

load_dotenv()

#os.getenv("AZURE_OPENAI_ENDPOINT")
endpoint = ""
deployment = "whisper"   # MUST match your actual deployment name
api_key = ""
api_version = "2024-06-01"


def transcribe_audio(audio_path: str) -> str:
    """
    Transcribes an audio file into text using OpenAI's Whisper model.

    Returns:
    str: The transcribed text of the audio file.
    """
    # TODO: Load the audio file.

    # TODO: Call the Whisper model to transcribe the audio file.
    client = AzureOpenAI(
    api_version=api_version,
    azure_endpoint=endpoint,
    api_key=api_key,
)

    # TODO: Extract the transcription and return it.
    with open(audio_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(
            model=deployment,
            file=audio_file
        )

    return response.text  # Replace this with your implementation

# Example Usage (for testing purposes, remove/comment when deploying):
#if __name__ == "__main__":
#    transcription = transcribe_audio(r"/Users/maheswarareddyp/Documents/Courses/Udacity/AzureGenAI/Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project/audio/Test-2.m4a")
#    print(transcription)

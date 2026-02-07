# prompt.py

import openai
import os
from openai import AzureOpenAI

from dotenv import load_dotenv

load_dotenv()

#os.getenv("AZURE_OPENAI_ENDPOINT")
endpoint = ""
deployment = "gpt-4.1"   # MUST match your actual deployment name
api_key = ""
api_version = "2024-12-01-preview"


def prompt_generation(prompt: str) -> str:
    """
    prompt generation using OpenAI's Whisper model.

    Returns:
    str: The transcribed text of the audio file as a prompt.
    """
    # TODO: Load the audio file.

    # TODO: Call the Whisper model to transcribe the audio file.
    client = AzureOpenAI(
    api_version=api_version,
    azure_endpoint=endpoint,
    api_key=api_key,
)

    # TODO: Extract the transcription and return it.
    response = client.chat.completions.create(
    messages=[{"role": "user", "content": prompt}],
    max_completion_tokens=500,
    temperature=1.0,
    top_p=1.0,
    frequency_penalty=0.0,
    presence_penalty=0.0,
    model=deployment
)

    return response.choices[0].message.content # Replace this with your implementation

# Example Usage (for testing purposes, remove/comment when deploying):
#if __name__ == "__main__":
#    transcription = "Hi, I purchased a product called digital pen from you from you from your website but that's terrible and I want to return it or do you have any upcoming voice update for that in the recent future I am not sure why it is not working thank you"
#    auido_text_prompt = f"""
#                            You are an expert prompt engineer for image generation models.
#                            Convert the following user description into a vivid, detailed, high‑quality image prompt.
#
#                            Requirements:
#                            - Keep the meaning of the original description
#                            - Add visual details only when helpful
#                            - Make the scene clear and easy for an image model to render
#                            - Use descriptive language (colors, lighting, mood, setting)
#                            - Output only the final prompt, nothing else
#
#
#                            User description:
#                            {transcription}
#                            """
#    transcription = prompt_generation(auido_text_prompt)
#    print(transcription)

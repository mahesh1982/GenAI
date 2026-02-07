# vision.py

import openai
from openai import AzureOpenAI
import base64
# Function to describe the generated image and annotate issues

endpoint = ""
api_key = ""
api_version = "2024-12-01-preview"
deployment = "gpt-4.1"   # Vision-enabled model



def describe_image(image_path: str) -> str:
    """
    Describes an image and identifies key visual elements related to the customer complaint.

    Returns:
    str: A description of the image, including the annotated details.
    """
    # TODO: Load the generated image.
    with open(image_path, "rb") as img:
        image_bytes = img.read()
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")
        image_data_url = f"data:image/png;base64,{image_b64}"

    # TODO: Call the model to describe the image and identify key elements.
    client = AzureOpenAI(
        api_version=api_version,
        azure_endpoint=endpoint,
        api_key=api_key,
    )

    # TODO: Extract the description and return it.
    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": image_data_url  
                    },
                    {
                        "type": "text",
                        "text": (
                            "Describe this image in detail. Identify the key visual elements, "
                            "objects, people, setting, lighting, mood, and any issues visible "
                            "related to the customer complaint."
                        )
                    }
                ]
            }
        ],
        max_completion_tokens=500
    )

    return response.choices[0].message.content  # Replace this with your implementation

# Example Usage (for testing purposes, remove/comment when deploying):
#if __name__ == "__main__":
#    description = describe_image(
#        r"/Users/maheswarareddyp/Documents/Courses/Udacity/AzureGenAI/Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project/output/logo.png"
#    )
#    print(description)

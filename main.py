# main.py

# Import functions from other modules
from whisper import transcribe_audio
from dalle import generate_image
from vision import describe_image
from gpt import classify_with_gpt
from prompt import prompt_generation
from annotate_image import annotate_image, draw_boxes
import json

# Main function to orchestrate the workflow

output_path_save = r"/Users/maheswarareddyp/Documents/Courses/Udacity/AzureGenAI/Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project copy/output/"
audio_path = r"/Users/maheswarareddyp/Documents/Courses/Udacity/AzureGenAI/Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project copy/audio/Test-4.m4a"
output_path = r"/Users/maheswarareddyp/Documents/Courses/Udacity/AzureGenAI/Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project copy/output/logo.png"
out_path = r"/Users/maheswarareddyp/Documents/Courses/Udacity/AzureGenAI/Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project copy/output/logo_annotated.png"
categories_file = r"/Users/maheswarareddyp/Documents/Courses/Udacity/AzureGenAI/Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project copy/categories.json"

def main():
    """
    Orchestrates the workflow for handling customer complaints.
    
    Steps include:
    1. Transcribe the audio complaint.
    2. Create a prompt from the transcription.
    3. Generate an image representing the issue.
    4. Describe the generated image.
    5. Annotate the reported issue in the image.
    6. Classify the complaint into a category/subcategory pair.
    
    Returns:
    None
    """
    # TODO: Call the function to transcribe the audio complaint.
    transcription = transcribe_audio(audio_path)
    print ("-" * 50)
    print("Transcription:", transcription)
    print ("-" * 50)
    with open(output_path_save + "transcription.txt", "w") as f:
        f.write(transcription)
    
    
    # TODO: Create a prompt from the transcription.
    auido_text_prompt = f"""
                            You are an expert prompt engineer for image generation models.
                            Convert the following user description into a vivid, detailed, high‑quality image prompt.

                            Requirements:
                            - Keep the meaning of the original description
                            - Add visual details only when helpful
                            - Make the scene clear and easy for an image model to render
                            - Use descriptive language (colors, lighting, mood, setting)
                            - Output only the final prompt, nothing else
                            - Highlight the visible defect in the product so that I can later place a bounding box around that specific area.
                            
                            User description:
                            {transcription}
                            """
    audio_to_image_prompt = prompt_generation(auido_text_prompt)
    print ("-" * 50)
    print("Generated Image Prompt:", audio_to_image_prompt)
    print ("-" * 50)

    
    # TODO: Generate an image based on the prompt.
    
    image_path = generate_image(output_path, audio_to_image_prompt)
    print ("-" * 50)
    print("Generated Image Path:", image_path)
    print ("-" * 50)

    # TODO: Describe the generated image.
    describe_image_output = describe_image(image_path)
    print ("-" * 50)
    print("Image Description:", describe_image_output)
    print ("-" * 50)
    with open(output_path_save + "image_description.txt", "w") as f:
        f.write(describe_image_output)

    # TODO: Annotate the reported issue in the image.
    #img_path = r"Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project/output/logo.png"
    
    annotations = annotate_image(image_path)
    print ("-" * 50)
    print("Annotations:", annotations)
    print ("-" * 50)

    draw_boxes(image_path, annotations, out_path)
    print ("-" * 50)
    print(f"Annotated image saved to: {out_path}")
    print ("-" * 50)

    # TODO: Classify the complaint based on the image description.
    classification_result = classify_with_gpt(describe_image_output, categories_file)
    print ("-" * 50)
    print("Classification Result:", classification_result)
    print ("-" * 50)
    with open(output_path_save + "classification.txt", "w") as f:
        f.write(json.dumps(classification_result, indent=2))

    # TODO: Print or store the results as required.

    pass  # Replace this with your implementation

# Example Usage (for testing purposes, remove/comment when deploying):
if __name__ == "__main__":
    main()
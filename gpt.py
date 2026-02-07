# gpt.py

import openai

# Function to classify the customer complaint based on the image description
import json
from openai import AzureOpenAI

endpoint = ""
api_key = ""
api_version = "2024-12-01-preview"
deployment = "gpt-4.1"   # Text-capable model

def classify_with_gpt(image_description: str, categories_file: str = "categories.json") -> dict:
    """
    Classifies the customer complaint into a category/subcategory based on the image description.

    Returns:
    str: The category and subcategory of the complaint.
    """
    with open(categories_file, "r") as f:
        categories = json.load(f)
        
    # TODO: Create a prompt that includes the image description and other relevant details.
    prompt = f"""
                You are a product complaint classifier.

                Here is the image description:
                \"\"\"
                {image_description}
                \"\"\"

                Here are the available categories and subcategories:
                {json.dumps(categories, indent=2)}

                Your task:
                1. Determine the most appropriate CATEGORY.
                2. Determine the most appropriate SUBCATEGORY.
                3. Return ONLY valid values from the list above.
                4. Output your answer strictly in this JSON format:

                {{
                "category": "CategoryName",
                "subcategory": "SubcategoryName"
                }}
                """

    # TODO: Call the GPT model to classify the complaint based on the prompt.
    client = AzureOpenAI(
        api_version=api_version,
        azure_endpoint=endpoint,
        api_key=api_key,
    )

    response = client.chat.completions.create(
        model=deployment,
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=200
    )

    raw_output = response.choices[0].message.content

    # TODO: Extract and return the classification result.
    fixed_output = raw_output.replace("'", '"')

    try:
        return json.loads(fixed_output)
    except json.JSONDecodeError:
        return {"category": "Unknown", "subcategory": "Unknown"}

# Example Usage (for testing purposes, remove/comment when deploying):
# if __name__ == "__main__":
#     classification = classify_with_gpt()
#     print(classification)
#image_description = """
#The customer is examining a digital pen with a visible defect on the pen tip.
#The laptop screen shows the product page for the pen.
#"""
#categories_file = r"/Users/maheswarareddyp/Documents/Courses/Udacity/AzureGenAI/Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project/categories.json"
#result = classify_with_gpt(image_description, categories_file)
#print(result)
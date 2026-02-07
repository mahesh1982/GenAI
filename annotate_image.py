import openai
from openai import AzureOpenAI
import base64
from PIL import Image, ImageDraw
import json
import re
# Function to describe the generated image and annotate issues

endpoint = ""
api_key = ""
api_version = "2024-12-01-preview"
deployment = "gpt-4.1"   # Vision-enabled model

def scale_box_20_percent(box, img_width, img_height):
    """
    Scales bounding box coordinates by +20%.
    Ensures values stay within image boundaries.
    """
    x1, y1, x2, y2 = box

    x1 = int(x1 * 1.7)
    y1 = int(y1 * 1.7)
    x2 = int(x2 * 1.7)
    y2 = int(y2 * 1.7)

    # Clamp to image boundaries
    x1 = max(0, min(x1, img_width - 1))
    y1 = max(0, min(y1, img_height - 1))
    x2 = max(0, min(x2, img_width - 1))
    y2 = max(0, min(y2, img_height - 1))

    return [x1, y1, x2, y2]

def annotate_image(image_path: str) -> str:
    """
    Analyzes the image and returns structured annotations describing
    defect locations using bounding boxes.
    """

    # Load and Base64 encode the image
    with open(image_path, "rb") as img:
        image_bytes = img.read()
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")
        image_data_url = f"data:image/png;base64,{image_b64}"

    client = AzureOpenAI(
        api_version=api_version,
        azure_endpoint=endpoint,
        api_key=api_key,
    )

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
                                    """You are a visual inspector whose goal is to detect physical damage or defects on any product.
                                    Carefully inspect the image at a fine-grained, pixel level. Look specifically for any physical 
                                    irregularities such as cracks, scratches, dents, bends, missing parts, surface damage, shape 
                                    deformation, color mismatches, or manufacturing defects.

                                    Think step-by-step before answering:
                                    1. Identify the main product or object in the image.
                                    2. Visually scan its surfaces, edges, and contours for irregularities.
                                    3. Compare the observed shape and surface to what a normal, undamaged version would look like.
                                    4. Decide whether any irregularity is a true physical defect.

                                    Before producing the bounding box:
                                    - Estimate the center point (x_center, y_center) of the defect.
                                    - Imagine zooming into the defect area at 400% magnification.
                                    - Determine the exact pixel boundaries of the defect with zero padding.
                                    - Refine the bounding box by adjusting each edge so it tightly touches the defect boundary.
                                    - Re-evaluate the bounding box a second time before returning the final JSON.

                                    Return ONLY valid JSON in this format:

                                    {
                                    "defects": [
                                        {
                                        "description": "text",
                                        "center": [x_center, y_center],
                                        "bounding_box": [x1, y1, x2, y2]
                                        }
                                    ]
                                    }

                                    If multiple defects exist, list each separately.
                                    If no physical defect is visible, return { "defects": [] }.
                                    You must ALWAYS return valid JSON."""
                        )
                    }
                ]
            }
        ],
        max_completion_tokens=500
    )

    raw = response.choices[0].message.content
    # Model may return single quotes → normalize to valid JSON
    json_match = re.search(r"\{[\s\S]*\}", raw)

    if not json_match:
        print("No JSON found in model output. Returning empty defects.")
        return {"defects": []}

    json_str = json_match.group(0)
    json_str = json_str.replace("'", '"')

    try:
        annotations = json.loads(json_str)
    except json.JSONDecodeError:
        print("JSON parsing failed. Raw JSON:", json_str)
        return {"defects": []}

    # Load image to get dimensions
    img = Image.open(image_path)
    width, height = img.size

    # Apply 20% scaling to each bounding box
    for defect in annotations.get("defects", []):
        if "bounding_box" in defect:
            defect["bounding_box"] = scale_box_20_percent(
                defect["bounding_box"], width, height
            )

    return annotations



def draw_boxes(image_path: str, annotations: dict, output_path: str):
    img = Image.open(image_path)
    draw = ImageDraw.Draw(img)

    for defect in annotations.get("defects", []):
        box = defect["bounding_box"]  # [x1, y1, x2, y2]
        draw.rectangle(box, outline="red", width=4)

    img.save(output_path)
    
#if __name__ == "__main__":
#    img_path = r"Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project/output/logo.png"
#    out_path = r"Chapter-4-Projet/cd13698-Building-Image-and-Vision-Generative-AI-Solutions-on-Azure-course/project/output/logo_annotated.png"

#    annotations = annotate_image(img_path)
#    print("Annotations:", annotations)

#    draw_boxes(img_path, annotations, out_path)
#    print(f"Annotated image saved to: {out_path}")


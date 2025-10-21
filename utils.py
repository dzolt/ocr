import re
import ast
from PIL import Image, ImageDraw, ImageFont


def parse_number(value: str) -> float:
    """Parse a string value to float, removing currency symbols and handling empty strings."""
    if not value:
        return 0.0
    # Remove currency symbols (€, $, etc.), spaces, and commas
    cleaned = re.sub(r'[€$£¥,\s]', '', str(value))
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return 0.0


def parse_json(json_output: str) -> str:
    """Extract JSON from markdown code block."""
    lines = json_output.splitlines()
    for i, line in enumerate(lines):
        if line == "```json":
            json_output = "\n".join(lines[i+1:])  # Remove everything before "```json"
            json_output = json_output.split("```")[0]  # Remove everything after the closing "```"
            break  # Exit the loop once "```json" is found
    return json_output


def plot_text_bounding_boxes(image_path: str, bounding_boxes: str):
    """
    Plots bounding boxes on an image with markers for each a name, using PIL, normalized coordinates, and different colors.

    Args:
        image_path: The path to the image file.
        bounding_boxes: A list of bounding boxes containing the name of the object
         and their positions in normalized [y1 x1 y2 x2] format.
    """
    # Load the image
    img = Image.open(image_path)
    width, height = img.size
    print(f"Image size: {img.size}")
    
    # Create a drawing object
    draw = ImageDraw.Draw(img)

    # Parsing out the markdown fencing
    bounding_boxes = parse_json(bounding_boxes)

    # Try to load a font, fall back to default if not available
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size=10)
    except:
        font = ImageFont.load_default()

    # Iterate over the bounding boxes
    for i, bounding_box in enumerate(ast.literal_eval(bounding_boxes)):
        color = 'green'

        # Convert normalized coordinates to absolute coordinates
        abs_y1 = int(bounding_box["bbox_2d"][1]/999 * height)
        abs_x1 = int(bounding_box["bbox_2d"][0]/999 * width)
        abs_y2 = int(bounding_box["bbox_2d"][3]/999 * height)
        abs_x2 = int(bounding_box["bbox_2d"][2]/999 * width)

        if abs_x1 > abs_x2:
            abs_x1, abs_x2 = abs_x2, abs_x1

        if abs_y1 > abs_y2:
            abs_y1, abs_y2 = abs_y2, abs_y1

        # Draw the bounding box
        draw.rectangle(
            ((abs_x1, abs_y1), (abs_x2, abs_y2)), outline=color, width=1
        )

        # Draw the text
        if "text_content" in bounding_box:
            draw.text((abs_x1, abs_y2), bounding_box["text_content"], fill=color, font=font)

    # Display the image
    img.show()


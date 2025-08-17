from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import requests

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")



# Example image (can be local file too)
img_url = "https://storage.googleapis.com/sfr-vision-language-research/BLIP/demo.jpg"



image = Image.open(requests.get(img_url, stream=True).raw)

# Preprocess
inputs = processor(images=image, return_tensors="pt")

# Generate caption
out = model.generate(**inputs)
caption = processor.decode(out[0], skip_special_tokens=True)

print("🖼️ Image Caption:", caption)

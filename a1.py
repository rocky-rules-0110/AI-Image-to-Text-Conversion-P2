import requests
import io
from PIL import Image
import config

# Helper function to query the Hugging Face API
def query_api(payload, model_id):
    api_url = f"https://api-inference.huggingface.co/models/{model_id}"
    headers = {"Authorization": f"Bearer {config.API_KEY}"}
    response = requests.post(api_url, headers=headers, json=payload)
    return response

def expand_prompt(prompt):
    print(f"Expanding prompt: '{prompt}'...")
    data = query_api({"inputs": prompt, "parameters": {"max_new_tokens": 50}}, config.TEXT_GEN_MODEL)
    return data.json()[0]['generated_text']

def generate_image(expanded_text):
    print(f"Generating image for: '{expanded_text}'...")
    api_url = f"https://api-inference.huggingface.co/models/{config.IMAGE_GEN_MODEL}"
    headers = {"Authorization": f"Bearer {config.API_KEY}"}
    
    response = requests.post(api_url, headers=headers, json={"inputs": expanded_text})
    image_bytes = response.content
    return Image.open(io.BytesIO(image_bytes))

def caption_image(image_obj):
    print("Generating caption for the new image...")
    buf = io.BytesIO()
    image_obj.save(buf, format='JPEG')
    image_bytes = buf.getvalue()
    
    api_url = f"https://api-inference.huggingface.co/models/{config.CAPTION_MODEL}"
    headers = {"Authorization": f"Bearer {config.API_KEY}"}
    
    response = requests.post(api_url, headers=headers, data=image_bytes)
    return response.json()

if __name__ == "__main__":
    user_input = input("Enter a short prompt (e.g., 'A futuristic city'): ")
    
    long_prompt = expand_prompt(user_input)
    print(f"Full Prompt: {long_prompt}\n")
    
    generated_img = generate_image(long_prompt)
    generated_img.save("output_image.jpg")
    print("Image saved as 'output_image.jpg'.")
    
    caption_result = caption_image(generated_img)
    print(f"AI Caption: {caption_result}")
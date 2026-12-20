import requests

url = "https://huggingface.co/spaces/Benjium/mail_classification3.hf.space/predict"  # Replace with your Hugging Face Space URL
payload = {"mail_text": "Please approve my leave request."}

response = requests.post(url, json=payload)
print(response.json())

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "models/baseline_phi3"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path).to("cuda")


def predict(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    outputs = model.generate(**inputs, max_new_tokens=5)

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return response.strip()


if __name__ == "__main__":
    print("Model loaded")
    test_prompt = """You are given a cybersecurity MCQ.

    Question: What does CIA triad stand for?

    Options:
    A) Confidentiality, Integrity, Availability
    B) Control, Integrity, Access
    C) Confidentiality, Identity, Access
    D) Control, Identity, Availability

    Answer:
    """
    print(predict(test_prompt)) 
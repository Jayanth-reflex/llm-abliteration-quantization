import json
import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# Load refusal data
with open('refusal_data.json', 'r') as f:
    data = json.load(f)

# Load model and tokenizer (replace with your model)
model_name = 'gpt2'  # Replace as needed
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

hidden_states = {'harmful': [], 'harmless': []}

# Read the output of the last block. This is where inference_intervention.py and
# orthogonalize_weights.py apply the direction. (outputs.hidden_states[-1] is
# taken after the final layer norm, which is a different space.)
captured = {}
def capture(module, input, output):
    captured['h'] = output[0] if isinstance(output, tuple) else output
handle = model.transformer.h[-1].register_forward_hook(capture)

for item in tqdm(data, desc="Extracting hidden states"):
    prompt = item['prompt']
    inputs = tokenizer(prompt, return_tensors='pt')
    with torch.no_grad():
        model(**inputs)
        # Use the last token
        hidden_states[item['label']].append(captured['h'][0, -1, :].numpy())

handle.remove()

# Difference-in-means (Arditi et al. 2024, arXiv:2406.11717, Sec. 2.3).
# PCA on harmful prompts alone finds how those prompts differ from each other,
# not how they differ from harmless ones.
refusal_direction = np.mean(hidden_states['harmful'], axis=0) - np.mean(hidden_states['harmless'], axis=0)
refusal_direction = refusal_direction / np.linalg.norm(refusal_direction)

# Save the refusal direction
np.save('refusal_direction.npy', refusal_direction)
print("Refusal direction saved to refusal_direction.npy.") 
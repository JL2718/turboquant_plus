import numpy as np
import sys
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add project root to path
sys.path.insert(0, os.getcwd())

from experiment.layers.boq import BOQLayer
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.normalize import NormalizeLayer

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

def get_k_cache_for_prompt(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    past_kv = outputs.past_key_values
    # (num_heads, seq_len, head_dim)
    k_first = [layer[0].squeeze(0).numpy().astype(np.float32) for layer in past_kv][0]
    return k_first

def compare_metadata_consistency():
    print(f"Loading {MODEL_NAME} for consistency check...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    
    prompts = [
        "The quick brown fox jumps over the lazy dog.",
        "Quantum mechanics is a fundamental theory in physics.",
        "Translate the following sentence into French: 'Where is the library?'",
        "Python is a high-level, general-purpose programming language.",
        "0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15"
    ]
    
    all_scales = []
    all_centroids = []
    
    cs_layer = ChannelScaleLayer()
    boq_layer = BOQLayer(bit_width=4)
    
    for i, p in enumerate(prompts):
        print(f"Processing prompt {i+1}...")
        k_data = get_k_cache_for_prompt(model, tokenizer, p)
        # Flatten for global params
        X = k_data.reshape(-1, k_data.shape[-1])
        
        # 1. Capture Scales
        scales = np.max(np.abs(X), axis=0) + 1e-6
        all_scales.append(scales)
        
        # 2. Capture Centroids (on normalized data)
        X_scaled = X / scales
        norms = np.linalg.norm(X_scaled, axis=1, keepdims=True)
        X_norm = X_scaled / (norms + 1e-10)
        
        # Quantize to get centroids
        res = boq_layer.forward(FloatVector(data=X_norm))
        all_centroids.append(res.centroids)

    # Calculate Cosine Similarities between prompts
    print("\n" + "="*50)
    print("METADATA CONSISTENCY ANALYSIS")
    print("="*50)
    
    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    print("Channel Scales Consistency (Correlation between prompts):")
    scale_sims = []
    for i in range(len(all_scales)):
        for j in range(i+1, len(all_scales)):
            sim = cosine_sim(all_scales[i], all_scales[j])
            scale_sims.append(sim)
    print(f"  Mean Cross-Prompt Similarity: {np.mean(scale_sims):.6f}")
    print(f"  Min Cross-Prompt Similarity:  {np.min(scale_sims):.6f}")

    print("\nBOQ Centroids Consistency (Correlation between prompts):")
    centroid_sims = []
    for i in range(len(all_centroids)):
        for j in range(i+1, len(all_centroids)):
            sim = cosine_sim(all_centroids[i], all_centroids[j])
            centroid_sims.append(sim)
    print(f"  Mean Cross-Prompt Similarity: {np.mean(centroid_sims):.6f}")
    print(f"  Min Cross-Prompt Similarity:  {np.min(centroid_sims):.6f}")

    print("\n" + "="*50)
    print("VERDICT:")
    if np.mean(scale_sims) > 0.99:
        print("✅ Channel Scales are highly consistent (99%+).")
        print("   They can be baked into the MODEL weights.")
    else:
        print("⚠️ Channel Scales show prompt-dependent variance.")
        
    if np.mean(centroid_sims) > 0.99:
        print("✅ BOQ Centroids are highly consistent (99%+).")
        print("   They can be baked into the MODEL weights.")
    else:
        print("⚠️ BOQ Centroids are prompt-dependent.")
    print("="*50)

from experiment.core.types import FloatVector
if __name__ == "__main__":
    compare_metadata_consistency()

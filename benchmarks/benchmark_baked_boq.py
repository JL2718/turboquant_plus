import numpy as np
import sys
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add project root to path
sys.path.insert(0, os.getcwd())

from experiment.layers.normalize import NormalizeLayer
from experiment.layers.channel_scale import ChannelScaleLayer
from experiment.layers.boq import BOQLayer
from experiment.pipelines.pipeline import QuantizationPipeline

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

def get_k_cache(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)
    past_kv = outputs.past_key_values
    k_layers = [layer[0].squeeze(0).numpy().astype(np.float32) for layer in past_kv]
    return k_layers[0]

class StaticScaleLayer(ChannelScaleLayer):
    def __init__(self, scales):
        super().__init__()
        self.scales = scales
    def forward(self, x):
        from experiment.core.types import ScaledVector
        return ScaledVector(data=x.data / self.scales, scales=self.scales)
    def get_metadata_bits(self, d, n): return 0

class StaticBOQLayer(BOQLayer):
    def __init__(self, centroids, bit_width):
        super().__init__(bit_width)
        self.fixed_centroids = centroids
    def forward(self, x):
        from experiment.core.types import QuantizedData
        from experiment.codebook import nearest_centroid_indices
        data = x.data.flatten()
        indices = nearest_centroid_indices(data, self.fixed_centroids)
        return QuantizedData(data=indices.reshape(x.data.shape), centroids=self.fixed_centroids, bit_width=self.bit_width)
    def get_metadata_bits(self, d, n): return 0

def run_baked_comparison():
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    
    # Calibration
    print("Calibrating on Prompt A...")
    k_a = get_k_cache(model, tokenizer, "The quick brown fox jumps over the lazy dog.")
    X_a = k_a[0].astype(np.float32) 
    
    # Use a high-quality calibration for the baked params
    calib_pipe = QuantizationPipeline([ChannelScaleLayer(), NormalizeLayer(), BOQLayer(bit_width=4, n_inits=10, n_refine=100)])
    res_a = calib_pipe.run_full_cycle(X_a)
    
    # Extract params from trace
    scales_a = calib_pipe.trace[1].scales
    centroids_a = calib_pipe.trace[3].centroids

    # Validation
    print("Validating on Prompt B...")
    k_b = get_k_cache(model, tokenizer, "Quantum computing is a type of computation whose operations can harness the phenomena of quantum mechanics.")
    X_b = k_b[0].astype(np.float32)
    
    # 1. Dynamic BOQ (High effort)
    dynamic_pipe = QuantizationPipeline([
        ChannelScaleLayer(), 
        NormalizeLayer(), 
        BOQLayer(bit_width=4, n_inits=20, n_refine=200) # Deep search
    ])
    res_dyn = dynamic_pipe.run_full_cycle(X_b)
    
    # 2. Baked BOQ
    baked_pipe = QuantizationPipeline([
        StaticScaleLayer(scales_a), 
        NormalizeLayer(), 
        StaticBOQLayer(centroids_a, 4)
    ])
    res_baked = baked_pipe.run_full_cycle(X_b)

    print("\n" + "="*60)
    print("BAKED BOQ VALIDATION (ENHANCED)")
    print("="*60)
    print(f"{'Method':<25} | {'MSE':<12} | {'Inference BPW'}")
    print("-" * 60)
    print(f"{'Dynamic BOQ (200 iter)':<25} | {res_dyn['mse']:.10f} | {res_dyn['bpw']:.4f}")
    print(f"{'Baked BOQ (Static)':<25} | {res_baked['mse']:.10f} | {res_baked['bpw']:.4f}")
    print("="*60)
    
    if res_dyn['mse'] < res_baked['mse']:
        print("✅ Logic Correct: Dynamic search found a better local minimum than static params.")
    else:
        print("❌ Logic Error: Baked MSE is still lower than deep dynamic search.")
        print("   This implies a structural bug in the dynamic pipeline state retrieval.")

if __name__ == "__main__":
    run_baked_comparison()

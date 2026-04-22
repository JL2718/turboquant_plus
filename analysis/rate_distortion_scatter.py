import json
import matplotlib.pyplot as plt
import numpy as np

def plot_rate_distortion_final():
    try:
        with open("analysis/benchmark_results_expanded.json", "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Expanded benchmark results not found.")
        return

    plt.figure(figsize=(12, 8))
    
    # Calculate Information Loss as (1 - Correlation^2) for the Y-axis
    # We'll use the 'deficit' or raw 'mse' if loss isn't in this specific json, 
    # but I made sure to save 'mse' and 'bpw'. 
    # Let's use MSE as the primary distortion metric for the scatter.
    
    methods = sorted(list(set(d['method'] for d in data)))
    cmap = plt.get_cmap('tab10')
    
    for i, method in enumerate(methods):
        method_data = [d for d in data if d['method'] == method]
        bpw = [d['bpw'] for d in method_data]
        mse = [d['mse'] for d in method_data]
        bits = [d['bits'] for d in method_data]
        
        sort_idx = np.argsort(bpw)
        bpw = np.array(bpw)[sort_idx]
        mse = np.array(mse)[sort_idx]
        bits = np.array(bits)[sort_idx]
        
        color = cmap(i)
        marker = 'o'
        ls = '-'
        if "BOQ" in method: marker = 's'
        if "Hybrid" in method: marker = '^'
        if "Uniform" in method: ls = ':'
            
        plt.plot(bpw, mse, marker=marker, ls=ls, label=method, color=color, markersize=8, alpha=0.8)
        
        for j, b in enumerate(bits):
            if b in [1, 2, 4, 8]:
                plt.annotate(f"{b}b", (bpw[j], mse[j]), textcoords="offset points", 
                             xytext=(0,10), ha='center', fontsize=9)

    plt.title("The Bias-Optimal Frontier: BPW vs Reconstruction MSE (d=64, n=256)")
    plt.xlabel("Bits Per Weight (BPW) - including 16-bit metadata")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.yscale('log')
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("analysis/rate_distortion_final_frontier.png", dpi=300)
    print("Saved 'analysis/rate_distortion_final_frontier.png'")

if __name__ == "__main__":
    plot_rate_distortion_final()

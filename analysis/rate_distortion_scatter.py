import json
import matplotlib.pyplot as plt
import numpy as np

def plot_rate_distortion():
    with open("analysis/benchmark_results.json", "r") as f:
        data = json.load(f)

    plt.figure(figsize=(12, 8))
    
    # Group by method
    methods = sorted(list(set(d['method'] for d in data)))
    
    # Use a consistent color mapping
    cmap = plt.get_cmap('tab10')
    
    for i, method in enumerate(methods):
        method_data = [d for d in data if d['method'] == method]
        bpw = [d['bpw'] for d in method_data]
        loss = [d['loss'] for d in method_data]
        bits = [d['bits'] for d in method_data]
        
        # Sort by BPW
        sort_idx = np.argsort(bpw)
        bpw = np.array(bpw)[sort_idx]
        loss = np.array(loss)[sort_idx]
        bits = np.array(bits)[sort_idx]
        
        # Highlight BOQ family in warmer colors, Baselines in cooler
        color = cmap(i)
        marker = 'o'
        ls = '-'
        if "BOQ" in method:
            marker = 's'
        if "Base" in method:
            ls = '--'
            
        plt.plot(bpw, loss, marker=marker, ls=ls, label=method, color=color, markersize=7, alpha=0.8)
        
        # Only annotate specific bit widths to avoid clutter (e.g., 2, 4, 8)
        for j, b in enumerate(bits):
            if b in [2, 4, 8]:
                plt.annotate(f"{b}b", (bpw[j], loss[j]), textcoords="offset points", 
                             xytext=(0,8), ha='center', fontsize=8, alpha=0.7)

    plt.title("Rate-Distortion Frontier: BPW vs Information Loss (Real K-Cache, d=64)")
    plt.xlabel("Bits Per Weight (BPW) - including metadata")
    plt.ylabel("Information Loss (1 - Correlation^2)")
    plt.yscale('log')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig("analysis/rate_distortion_scatter.png", dpi=300)
    print("Saved 'analysis/rate_distortion_scatter.png'")

if __name__ == "__main__":
    plot_rate_distortion()

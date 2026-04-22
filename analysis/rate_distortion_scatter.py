import json
import matplotlib.pyplot as plt
import numpy as np

def plot_global_frontier():
    try:
        with open("analysis/benchmark_results_ultimate.json", "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Global benchmark results not found.")
        return

    plt.figure(figsize=(12, 8))
    methods = sorted(list(set(d['method'] for d in data)))
    cmap = plt.get_cmap('tab10')
    
    for i, method in enumerate(methods):
        method_data = [d for d in data if d['method'] == method]
        bpw = [d['bpw'] for d in method_data]
        loss = [d['mse'] for d in method_data] # Using MSE for raw distortion
        bits = [d['bits'] for d in method_data]
        
        sort_idx = np.argsort(bpw)
        bpw = np.array(bpw)[sort_idx]
        loss = np.array(loss)[sort_idx]
        bits = np.array(bits)[sort_idx]
        
        color = cmap(i)
        marker = 's' if "BOQ" in method else 'o'
        ls = '-' if "BOQ" in method or "FastRot" in method else '--'
        
        plt.plot(bpw, loss, marker=marker, ls=ls, label=method, color=color, markersize=7, alpha=0.8)
        
        for j, b in enumerate(bits):
            if b in [2, 4, 8]:
                plt.annotate(f"{b}b", (bpw[j], loss[j]), textcoords="offset points", 
                             xytext=(0,8), ha='center', fontsize=8)

    plt.title("Head-Global Rate-Distortion Frontier (All Layers, d=128)")
    plt.xlabel("Bits Per Weight (BPW) - amortized across 28 layers")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.yscale('log')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("analysis/rate_distortion_global_frontier.png", dpi=300)
    print("Saved 'analysis/rate_distortion_global_frontier.png'")

if __name__ == "__main__":
    plot_global_frontier()

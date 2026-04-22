import json
import matplotlib.pyplot as plt
import numpy as np

def plot_global_frontier():
    try:
        with open("analysis/benchmark_results_hybrid.json", "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Hybrid benchmark results not found.")
        return

    plt.figure(figsize=(12, 8))
    # Extract unique method names
    methods = sorted(list(set(d['method'] for d in data)))
    cmap = plt.get_cmap('tab10')
    
    for i, method in enumerate(methods):
        method_data = [d for d in data if d['method'] == method]
        bpw = [d['bpw'] for d in method_data]
        # Use Information Deficit as the Y-axis for definitive efficiency visualization
        deficit = [d['deficit'] for d in method_data]
        bits = [d['bits'] for d in method_data]
        
        sort_idx = np.argsort(bpw)
        bpw = np.array(bpw)[sort_idx]
        deficit = np.array(deficit)[sort_idx]
        bits = np.array(bits)[sort_idx]
        
        color = cmap(i)
        marker = 'o'
        if "KMeans" in method: marker = 's'
        if "Hybrid" in method: marker = '^'
        
        plt.plot(bpw, deficit, marker=marker, label=method, color=color, markersize=8, alpha=0.8)
        
        for j, b in enumerate(bits):
            plt.annotate(f"{b}b", (bpw[j], deficit[j]), textcoords="offset points", 
                         xytext=(0,10), ha='center', fontsize=9)

    plt.title("Information Retrieval Deficit: Stored bits vs. Recovered Precision")
    plt.xlabel("Bits Per Weight (BPW) - including amortized metadata")
    plt.ylabel("Information Deficit (Bits) - [Lower is more efficient]")
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig("analysis/information_deficit_frontier.png", dpi=300)
    print("Saved 'analysis/information_deficit_frontier.png'")

if __name__ == "__main__":
    plot_global_frontier()

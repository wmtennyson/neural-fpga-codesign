import json
import time
import numpy as np
import torch
from model import ECGNet

MODEL_PATH = "models/ecg_cnn_cw.pt"
INPUT_SHAPE = (1, 1, 187)
WARMUP = 500
ITERS = 5000


def get_cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def bench(model, x, num_threads):
    torch.set_num_threads(num_threads)
    with torch.inference_mode():
        for _ in range(WARMUP):
            _ = model(x)
        times_us = []
        for _ in range(ITERS):
            t0 = time.perf_counter()
            _ = model(x)
            times_us.append((time.perf_counter() - t0) * 1e6)
    arr = np.array(times_us)
    return {
        "threads": num_threads,
        "mean_us": round(float(arr.mean()), 2),
        "median_us": round(float(np.median(arr)), 2),
        "p95_us": round(float(np.percentile(arr, 95)), 2),
        "p99_us": round(float(np.percentile(arr, 99)), 2),
        "throughput_inf_per_s": round(float(1e6 / np.median(arr)), 2),
    }


if __name__ == "__main__":
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = ECGNet()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    x = torch.randn(*INPUT_SHAPE)
    default_threads = torch.get_num_threads()

    results = {
        "cpu": get_cpu_name(),
        "torch_version": torch.__version__,
        "model_path": MODEL_PATH,
        "input_shape": list(INPUT_SHAPE),
        "warmup": WARMUP,
        "iters": ITERS,
        "single_thread": bench(model, x, 1),
        "multi_thread": bench(model, x, default_threads),
    }

    with open("results/cpu_benchmark.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

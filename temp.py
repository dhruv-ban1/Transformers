import time

import torch


def benchmark_matmul(device, size, repetitions, warmups=3):
    torch.manual_seed(42)
    matrix_a = torch.randn((size, size), dtype=torch.float32, device=device)
    matrix_b = torch.randn((size, size), dtype=torch.float32, device=device)

    with torch.inference_mode():
        for _ in range(warmups):
            torch.matmul(matrix_a, matrix_b)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(repetitions):
            result = torch.matmul(matrix_a, matrix_b)

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    return elapsed, result


print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

size = 2048
repetitions = 10
cpu_device = torch.device("cpu")

cpu_time, cpu_result = benchmark_matmul(cpu_device, size, repetitions)
cpu_seconds = cpu_time / repetitions
print(f"CPU: {cpu_seconds:.6f} seconds per matmul")

if torch.cuda.is_available():
    gpu_device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA runtime: {torch.version.cuda}")

    gpu_time, gpu_result = benchmark_matmul(gpu_device, size, repetitions)
    gpu_seconds = gpu_time / repetitions

    print(f"GPU: {gpu_seconds:.6f} seconds per matmul")
    print(f"GPU is approximately {cpu_seconds / gpu_seconds:.2f}x faster")

    max_difference = torch.max(
        torch.abs(cpu_result - gpu_result.to("cpu"))
    ).item()
    print(f"Maximum CPU/GPU result difference: {max_difference:.8f}")
else:
    print("GPU benchmark skipped: PyTorch cannot detect a usable CUDA GPU.")

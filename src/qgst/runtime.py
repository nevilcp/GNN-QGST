"""PyTorch runtime helpers shared by the experiments."""

from time import perf_counter

import torch

WARMUP_BATCHES = 3


def require_cuda(requested):
    """Resolve an accessible CUDA device for training, evaluation, and scaling."""
    try:
        device = torch.device("cuda" if requested == "auto" else requested)
    except (RuntimeError, TypeError) as error:
        raise ValueError(str(error)) from error
    if device.type != "cuda":
        raise ValueError("QGST compute stages require CUDA. Use --device cuda or a CUDA index such as cuda:0.")
    if not torch.backends.cuda.is_built():
        raise ValueError("PyTorch was installed without CUDA. Install the CUDA build from the README.")
    if not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Run on a host with access to a supported NVIDIA GPU.")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {device.index} is unavailable in this process")
    return device


def warm_up(model, batch):
    """Run the same number of untimed forward passes in every benchmark."""
    for _ in range(WARMUP_BATCHES):
        model(batch)


def time_forward(model, batch, device, *, repeats=1):
    """Return the final output and elapsed seconds for forward passes on prepared inputs."""
    # Exclude earlier CUDA work and wait for the timed kernels to finish
    torch.cuda.synchronize(device)
    start = perf_counter()
    for _ in range(repeats):
        output = model(batch)
    torch.cuda.synchronize(device)
    return output, perf_counter() - start


def forward_metadata(device, batch_size):
    """Describe the timing scope and runtime settings of a forward benchmark."""
    return {
        "device": str(device), "hardware": torch.cuda.get_device_name(device), "torch_threads": torch.get_num_threads(),
        "batch_size": batch_size, "warmup_batches": WARMUP_BATCHES,
        "timing_scope": "model_forward_on_prepared_device_resident_inputs",
    }

"""Writable scratch mappings for the large CPU-side weights in QuaRot."""
import mmap
import os
import tempfile

import numpy as np
import torch

def spill_weight(parameter):
    root = os.environ.get("QUAROT_CPU_SPILL_DIR")
    if not root or parameter.device.type != "cpu" or parameter.numel() < 65536:
        return
    source = parameter.detach()
    # Preserve transposed, dense weight layouts produced by Hadamard rotations.
    shape, strides = source.shape, source.stride()
    span = 1 + sum((dim - 1) * step for dim, step in zip(shape, strides))
    required = span * source.element_size()
    backing = getattr(parameter, "_quarot_spill_backing", None)
    if backing is None:
        fd, path = tempfile.mkstemp(dir=root, suffix=".weights")
        try:
            if hasattr(os, "posix_fallocate"):
                os.posix_fallocate(fd, 0, required)
        except OSError:
            os.unlink(path)
            raise
        finally:
            os.close(fd)
        backing = np.memmap(path, mode="w+", dtype=np.uint8, shape=(required,))
        os.unlink(path)  # The kernel reclaims scratch bytes even if Colab kills this process.
        parameter._quarot_spill_backing = backing
    if required > backing.nbytes:
        raise RuntimeError("Unexpected increase in weight storage requirements")
    mapped = torch.from_numpy(backing).view(source.dtype).as_strided(shape, strides)
    if source.data_ptr() != mapped.data_ptr():
        mapped.copy_(source)
        # Mutate storage, retaining the Parameter shared by each wrapper and Linear.
        parameter.data = mapped
    backing.flush()
    if hasattr(backing._mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        backing._mmap.madvise(mmap.MADV_DONTNEED)


def spill_module(module):
    if os.environ.get("QUAROT_CPU_SPILL_DIR"):
        for parameter in module.parameters():
            spill_weight(parameter)


def calibration_buffer(shape, dtype, device):
    # The collector and the replay loop overwrite every sequence before reading.
    if not os.environ.get("QUAROT_DISK_CALIBRATION"):
        return torch.empty(shape, dtype=dtype, device=device)
    root = os.environ["QUAROT_CPU_SPILL_DIR"]
    elements = int(np.prod(shape))
    with tempfile.NamedTemporaryFile(dir=root) as f:
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(f.fileno(), 0, elements * torch.empty((), dtype=dtype).element_size())
        return torch.from_file(f.name, shared=True, size=elements, dtype=dtype).reshape(shape)

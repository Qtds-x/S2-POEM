import importlib
import platform
import shutil
import subprocess
import sys


EXPECTED = {
    "Python": "3.8",
    "torch": "1.10.0+cu113",
    "spconv": "2.3.6",
    "numpy": "1.21.4",
    "yaml": "6.0.3",
    "tqdm": "4.61.2",
    "cv2": "4.13.0",
    "pandas": "2.0.3",
}


def module_version(name):
    module = importlib.import_module(name)
    return getattr(module, "__version__", "unknown")


def main():
    print(f"Platform: {platform.platform()}")
    print(f"Python: {platform.python_version()}")
    print(f"Executable: {sys.executable}")

    errors = []
    print(f"Reference Python: {EXPECTED['Python']}.x (Linux)")

    for name in ("torch", "spconv", "numpy", "yaml", "tqdm", "cv2", "pandas"):
        try:
            version = module_version(name)
            print(f"{name}: {version} (reference: {EXPECTED[name]})")
        except Exception as error:
            errors.append(f"{name} import failed: {error}")

    try:
        import torch
        import spconv.pytorch as spconv

        print(f"PyTorch CUDA runtime: {torch.version.cuda} (reference: 11.3)")
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot access a CUDA device")
        print(f"GPU: {torch.cuda.get_device_name()}")
        with torch.inference_mode():
            sparse_input = spconv.SparseConvTensor(
                torch.ones((2, 4), device="cuda"),
                torch.tensor(
                    [[0, 0, 0, 0], [0, 1, 1, 1]], dtype=torch.int32, device="cuda"
                ),
                [8, 8, 8],
                1,
            )
            layer = spconv.SubMConv3d(4, 4, 3, bias=False).cuda().eval()
            if not torch.isfinite(layer(sparse_input).features).all().item():
                raise RuntimeError("spconv returned non-finite features")
        print("CUDA/spconv smoke test: passed")
    except Exception as error:
        errors.append(f"CUDA/spconv smoke test failed: {error}")

    nvcc = shutil.which("nvcc")
    if nvcc is None:
        print("nvcc: not on PATH (needed to build HAIS from source)")
    else:
        try:
            output = subprocess.check_output([nvcc, "--version"], text=True)
            print(f"nvcc: {output.strip().splitlines()[-1]}")
        except (OSError, subprocess.SubprocessError) as error:
            print(f"nvcc version check failed: {error}")

    try:
        from lib.hais_ops import HAIS_OP

        for symbol in ("voxelize_idx", "voxelize_fp", "voxelize_bp"):
            if not callable(getattr(HAIS_OP, symbol, None)):
                raise RuntimeError(f"HAIS_OP does not export {symbol}")
        print(f"HAIS_OP: available ({HAIS_OP.__file__})")
    except Exception as error:
        errors.append(
            "HAIS_OP is unavailable. Build it with "
            "'cd lib/hais_ops && python setup.py build_ext --inplace'. "
            f"Original error: {error}"
        )

    if errors:
        print("\nEnvironment check failed:")
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(1)

    print("\nEnvironment check passed.")


if __name__ == "__main__":
    main()

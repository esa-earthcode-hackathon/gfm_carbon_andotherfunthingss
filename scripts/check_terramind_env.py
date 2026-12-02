"""Diagnose whether the current Python environment can run TerraMind.

Usage (JupyterHub terminal or a notebook cell):
    python check_terramind_env.py            # checks only
    python check_terramind_env.py --model    # also downloads TerraMind tiny and runs a dummy forward pass

Share the full output with IT support when requesting an environment.
"""
import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback

REQUIRED = [
    # core DL
    "torch", "torchvision", "lightning", "timm", "einops", "huggingface_hub",
    "terratorch", "torchgeo", "segmentation_models_pytorch", "diffusers",
    # geospatial / datacube
    "numpy", "xarray", "rioxarray", "rasterio", "geopandas", "pyproj",
    "dask", "zarr", "pystac_client", "odc.stac",
    # ML / misc
    "sklearn", "pandas", "matplotlib",
]
OPTIONAL = ["onnx", "onnxruntime", "openeo", "xcube", "laspy", "pdal", "ipywidgets"]


def section(title):
    print(f"\n=== {title} " + "=" * max(0, 60 - len(title)))


def mem_gb():
    try:
        with open("/proc/meminfo") as f:
            info = {l.split(":")[0]: int(l.split()[1]) for l in f}
        return info["MemTotal"] / 1e6, info.get("MemAvailable", 0) / 1e6
    except Exception:
        return None, None


def check_system():
    section("System")
    print("Python      :", sys.version.split()[0], "@", sys.executable)
    print("Platform    :", platform.platform())
    print("CPU cores   :", os.cpu_count())
    total, avail = mem_gb()
    if total:
        print(f"RAM         : {total:.1f} GB total, {avail:.1f} GB available")
    du = shutil.disk_usage(os.path.expanduser("~"))
    print(f"Home disk   : {du.free / 1e9:.1f} GB free of {du.total / 1e9:.1f} GB")
    user_site = os.path.expanduser(f"~/.local/lib/python{sys.version_info.major}.{sys.version_info.minor}")
    if os.path.isdir(user_site):
        print("WARNING     : user-site packages found in", user_site,
              "(pip --user installs can shadow the environment's own packages)")


def check_gpu():
    section("GPU")
    smi = shutil.which("nvidia-smi")
    if smi:
        out = subprocess.run([smi, "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True)
        print("nvidia-smi  :", out.stdout.strip() or out.stderr.strip())
    else:
        print("nvidia-smi  : not found (no NVIDIA GPU visible)")
    try:
        import torch
        print("torch       :", torch.__version__, "| CUDA build:", torch.version.cuda)
        print("CUDA avail  :", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("Device      :", torch.cuda.get_device_name(0))
    except ImportError:
        print("torch       : NOT INSTALLED")


def check_packages():
    section("Packages")
    missing = []
    for group, names in (("required", REQUIRED), ("optional", OPTIONAL)):
        for name in names:
            try:
                mod = importlib.import_module(name)
                ver = getattr(mod, "__version__", "?")
                print(f"[ok]      {name:30s} {ver}")
            except Exception as e:  # ImportError or broken install
                tag = "MISSING " if group == "required" else "optional"
                print(f"[{tag}] {name:30s} {type(e).__name__}: {str(e)[:80]}")
                if group == "required":
                    missing.append(name)
    return missing


def check_network():
    section("Network")
    import urllib.request
    for url in ("https://huggingface.co", "https://pypi.org/simple/",
                "https://earth-search.aws.element84.com/v1"):
        try:
            urllib.request.urlopen(url, timeout=10)
            print(f"[ok]      {url}")
        except Exception as e:
            print(f"[FAIL]    {url}  ({type(e).__name__}: {str(e)[:60]})")


def check_model():
    section("TerraMind smoke test")
    try:
        import torch
        from terratorch import BACKBONE_REGISTRY
        device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.time()
        model = BACKBONE_REGISTRY.build("terramind_v1_tiny", pretrained=True,
                                        modalities=["S2L2A", "S1GRD"])
        model = model.to(device).eval()
        print(f"Loaded terramind_v1_tiny on {device} in {time.time() - t0:.1f}s")
        x = {"S2L2A": torch.randn(1, 12, 224, 224, device=device),
             "S1GRD": torch.randn(1, 2, 224, 224, device=device)}
        with torch.no_grad():
            out = model(x)
        shapes = [tuple(o.shape) for o in out] if isinstance(out, (list, tuple)) else tuple(out.shape)
        print("Forward pass OK, output shape(s):", shapes)
    except Exception:
        print("TerraMind smoke test FAILED:")
        traceback.print_exc()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true", help="download TerraMind tiny and run a forward pass")
    args = ap.parse_args()

    check_system()
    check_gpu()
    missing = check_packages()
    check_network()
    if args.model:
        check_model()

    section("Summary")
    print("Missing required packages:", ", ".join(missing) if missing else "none")

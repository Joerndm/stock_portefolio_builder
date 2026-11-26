import logging
import os
import shutil
import subprocess
from typing import Any, Dict, Optional


def _log_info(logger: Optional[logging.Logger], message: str, *args) -> None:
    if logger is None:
        print(message % args if args else message)
        return
    logger.info(message, *args)


def _log_warning(logger: Optional[logging.Logger], message: str, *args) -> None:
    if logger is None:
        print(message % args if args else message)
        return
    logger.warning(message, *args)


def _load_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is not installed. Install ML dependencies with: "
            "pip install -r requirements_PY_3_12_ml.txt"
        ) from exc

    return tf


def _run_nvidia_smi() -> Optional[str]:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    try:
        completed = subprocess.run(
            [nvidia_smi, "-L"],
            check=False,
            capture_output=True,
            text=True,
            timeout=8,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (completed.stdout or completed.stderr or "").strip()
    return output or None


def diagnose_gpu_runtime(tf_module=None) -> Dict[str, Any]:
    """Collect host/container clues for why TensorFlow may not see a GPU."""
    diagnosis = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nvidia_visible_devices": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
        "nvidia_driver_capabilities": os.environ.get("NVIDIA_DRIVER_CAPABILITIES"),
        "nvidia_smi": _run_nvidia_smi(),
        "physical_gpus": [],
        "tf_built_with_cuda": None,
        "tf_cuda_version": None,
        "tf_cudnn_version": None,
        "tf_compute_capabilities": None,
        "hint": None,
    }
    tf = tf_module
    if tf is None:
        try:
            tf = _load_tensorflow()
        except ImportError as exc:
            diagnosis["hint"] = str(exc)
            return diagnosis

    try:
        diagnosis["physical_gpus"] = [
            getattr(device, "name", str(device))
            for device in tf.config.list_physical_devices("GPU")
        ]
    except (RuntimeError, ValueError) as exc:
        diagnosis["hint"] = f"TensorFlow GPU enumeration failed: {exc}"

    build_info = getattr(getattr(tf, "sysconfig", None), "get_build_info", None)
    if callable(build_info):
        try:
            info = build_info()
            diagnosis["tf_built_with_cuda"] = bool(info.get("is_cuda_build"))
            diagnosis["tf_cuda_version"] = info.get("cuda_version")
            diagnosis["tf_cudnn_version"] = info.get("cudnn_version")
            diagnosis["tf_compute_capabilities"] = info.get("cuda_compute_capabilities")
        except (RuntimeError, ValueError, TypeError):
            pass

    if diagnosis["physical_gpus"]:
        diagnosis["hint"] = None
        return diagnosis

    if diagnosis["nvidia_smi"] is None:
        diagnosis["hint"] = (
            "nvidia-smi is not visible inside this container. Recreate `ml` after "
            "enabling Docker Desktop WSL2 GPU passthrough, then verify with "
            "`docker compose exec ml nvidia-smi`."
        )
    elif diagnosis["tf_built_with_cuda"] is False:
        diagnosis["hint"] = (
            "This TensorFlow build is CPU-only. The `ml` service must use "
            "Dockerfile.ml.gpu / tensorflow:*-gpu."
        )
    elif _looks_like_unsupported_blackwell(diagnosis["nvidia_smi"]):
        diagnosis["hint"] = (
            "nvidia-smi can see an RTX 50-series (Blackwell, sm_120) GPU, but "
            "the official TensorFlow 2.21 GPU image is built for CUDA 12.5 / "
            "cuDNN 9.3 and does not ship Blackwell kernels. Sklearn models stay "
            "on CPU. Sequence models (LSTM/TCN) need a CUDA 12.8+ or CUDA 13 "
            "TensorFlow build before TF will register this device."
        )
    else:
        diagnosis["hint"] = (
            "A host NVIDIA device is present, but TensorFlow could not load GPU "
            "libraries (often a driver/toolkit mismatch with "
            "tensorflow/tensorflow:2.21.0-gpu, which targets CUDA 12.5 / "
            "cuDNN 9.3). Sklearn models still run on CPU."
        )
    return diagnosis


def _looks_like_unsupported_blackwell(nvidia_smi_output: Optional[str]) -> bool:
    if not nvidia_smi_output:
        return False
    text = nvidia_smi_output.lower()
    return any(
        marker in text
        for marker in (
            "rtx 5050",
            "rtx 5060",
            "rtx 5070",
            "rtx 5080",
            "rtx 5090",
            "geforce rtx 50",
        )
    )


def configure_tensorflow_gpu(memory_limit_mb: int, logger: Optional[logging.Logger] = None) -> bool:
    """Configure TensorFlow GPU memory limits and fall back to CPU safely."""
    tf = _load_tensorflow()
    diagnosis = diagnose_gpu_runtime(tf_module=tf)
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        _log_info(logger, "[GPU] No GPU detected, using CPU.")
        if diagnosis.get("nvidia_smi"):
            _log_info(logger, "[GPU] nvidia-smi: %s", diagnosis["nvidia_smi"].splitlines()[0])
        else:
            _log_info(logger, "[GPU] nvidia-smi is not available inside this process.")
        _log_info(
            logger,
            "[GPU] CUDA_VISIBLE_DEVICES=%s NVIDIA_VISIBLE_DEVICES=%s NVIDIA_DRIVER_CAPABILITIES=%s",
            diagnosis["cuda_visible_devices"],
            diagnosis["nvidia_visible_devices"],
            diagnosis["nvidia_driver_capabilities"],
        )
        if diagnosis.get("hint"):
            _log_warning(logger, "[GPU] %s", diagnosis["hint"])
        return False

    try:
        for gpu in gpus:
            tf.config.experimental.set_virtual_device_configuration(
                gpu,
                [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=memory_limit_mb)]
            )
        _log_info(
            logger,
            "[GPU] Configured %d GPU(s) with %dMB memory limit.",
            len(gpus),
            memory_limit_mb,
        )
        return True
    except (RuntimeError, ValueError) as error:
        _log_warning(logger, "[GPU] Configuration failed (%s), falling back to CPU.", error)
        try:
            tf.config.set_visible_devices([], 'GPU')
        except (RuntimeError, ValueError):
            pass
        return False

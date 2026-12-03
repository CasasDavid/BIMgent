
import time
from pathlib import Path

import torch
from conf.config import Config


def main():

    # Load Revit configuration
    config = Config()
    config.load_env_config("conf/env_config_revit.json")

    # Import OmniProvider AFTER loading configuration
    from BIMgent.provider.omni_provider.omni_provider import OmniProvider

    input_path = Path("experiments/input/revit.png")
    output_path = Path("experiments/output/revit_annotated.png")

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading OmniParser models...")

    start = time.perf_counter()
    omni = OmniProvider()

    print(f"Model loading time: {time.perf_counter() - start:.2f} s")

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    print("Processing Revit screenshot...")

    start = time.perf_counter()

    result = omni.process_image(
        image_path=str(input_path),
        out_path=str(output_path)
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    # Save detected elements
    text_path = Path("experiments/output/revit_elements.txt")
    text_path.write_text(
        result or "No elements detected.",
        encoding="utf-8"
    )

    print("\n--- RESULTS ---")
    print(result)
    print(f"\nProcessing time: {elapsed:.2f} s")

    if torch.cuda.is_available():
        memory = torch.cuda.max_memory_allocated() / 1024**2
        print(f"Peak PyTorch GPU memory: {memory:.2f} MiB")

    print(f"Annotated image: {output_path}")
    print(f"Detected elements: {text_path}")


if __name__ == "__main__":
    main()

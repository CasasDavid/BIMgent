
import ast
import json
import time
import re
import numpy as np

from pathlib import Path
from time import perf_counter

import pyautogui
from PIL import Image

from conf.config import Config


def main():

    total_start = perf_counter()
    timings = {}

    # --------------------------------------------------
    # 1. Configuration
    # --------------------------------------------------

    config = Config()
    config.load_env_config("conf/env_config_revit.json")

    print("\n--- IMPORTING OMNIPARSER ---", flush=True)

    start = perf_counter()

    from BIMgent.provider.omni_provider.omni_provider import OmniProvider

    timings["OmniParser imports"] = perf_counter() - start

    print(
        f"OmniParser imported in "
        f"{timings['OmniParser imports']:.2f} s",
        flush=True
    )

    from BIMgent.provider.loop_providers.skill_generator_provider import (
        VisionDrivenAgentsProvider
    )

    from BIMgent.provider.loop_providers.skill_executor import (
        execute_actions
    )

    from BIMgent.provider.ui_controller import MouseController

    from BIMgent.provider.screenshots_processor import (
        ScreenshotsProcessor
    )

    output_dir = Path("experiments/output/full_cycle")
    output_dir.mkdir(parents=True, exist_ok=True)

    pyautogui.FAILSAFE = True

    task_description = "Activate the Wall creation tool in Revit."

    current_sub_step = {
        "action_name": "Activate Wall tool",
        "action_type": "Vision-Driven",
        "description": task_description
    }

    # --------------------------------------------------
    # 2. Initialize components
    # --------------------------------------------------

    print("\n--- INITIALIZING COMPONENTS ---")

    start = perf_counter()

    omni_provider = OmniProvider()
    agent = VisionDrivenAgentsProvider(task_description)
    controller = MouseController()
    screenshots = ScreenshotsProcessor()

    timings["Initialization"] = perf_counter() - start

    # --------------------------------------------------
    # 3. Locate and activate Revit automatically
    # --------------------------------------------------

    print("\n--- LOCATING REVIT ---")

    revit_windows = [
        window
        for window in pyautogui.getAllWindows()
        if "Autodesk Revit" in window.title
    ]

    if not revit_windows:
        raise RuntimeError("No Revit window found.")

    revit_window = revit_windows[0]

    print(f"Revit found: {revit_window.title}")

    if revit_window.isMinimized:
        revit_window.restore()

    try:
        pyautogui.press("alt")
        revit_window.activate()

    except Exception as e:
        print(f"Activation warning: {e}")

    # Wait until Revit becomes the foreground window
    for attempt in range(20):

        time.sleep(0.5)

        active_window = pyautogui.getActiveWindow()

        if (
            active_window is not None
            and active_window._hWnd == revit_window._hWnd
        ):
            break

    else:
        active_window = pyautogui.getActiveWindow()

        print(f"Expected window: {revit_window.title}")
        print(f"Actual window: {active_window.title if active_window else None}")

        raise RuntimeError("Could not activate Revit.")

    print("Revit activated successfully.")

    if not revit_window.isMaximized:
        revit_window.maximize()

    time.sleep(2)

    initial_window_handle = revit_window._hWnd

    cycle_start = perf_counter()   

    # --------------------------------------------------
    # 4. Capture initial screenshot
    # --------------------------------------------------

    print("\n--- INITIAL SCREENSHOT ---")

    start = perf_counter()

    before_path = screenshots.screenshot_capture(
        str(output_dir),
        "before.png"
    )

    if not before_path:
        raise RuntimeError("Screenshot capture failed.")

    with Image.open(before_path) as image:
        if image.size != tuple(pyautogui.size()):
            raise RuntimeError("Screenshot and screen sizes do not match.")

    timings["Initial screenshot"] = perf_counter() - start

    # --------------------------------------------------
    # 5. OmniParser
    # --------------------------------------------------

    print("\n--- OMNIPARSER ---")

    start = perf_counter()

    annotated_path = str(output_dir / "annotated.png")

    metadata = omni_provider.process_image(
        before_path,
        annotated_path
    )

    if not metadata:
        raise RuntimeError("OmniParser returned no metadata.")

    (output_dir / "metadata.txt").write_text(
        metadata,
        encoding="utf-8"
    )

    timings["OmniParser"] = perf_counter() - start

    # --------------------------------------------------
    # 6. Action Generator
    # --------------------------------------------------

    print("\n--- ACTION GENERATOR ---")

    start = perf_counter()

    response = agent.action_generate(
        description=current_sub_step,
        full_path=annotated_path,
        meta_info=metadata,
        reasons="No previous failed attempts.",
        previous_working_process={}
    )

    result = json.loads(response)

    actions = result["actions"]

    # Support both string and list responses
    if isinstance(actions, str):
        actions = ast.literal_eval(actions)

    if not isinstance(actions, list):
        raise ValueError("Invalid actions format.")

    if not all(isinstance(action, str) for action in actions):
        raise ValueError("All actions must be strings.")

    timings["Action Generator"] = perf_counter() - start

    print("\nGenerated actions:")

    for action in actions:
        print(action)

    # --------------------------------------------------
    # 7. Validate and execute actions
    # --------------------------------------------------

    print("\n--- EXECUTING ACTIONS ---")

    start = perf_counter()

    # Restrict this experiment to one mouse movement
    # followed by one left click.
    if not isinstance(actions, list) or len(actions) != 2:
        raise ValueError("Unexpected action sequence.")

    if not all(isinstance(a, str) for a in actions):
        raise ValueError("Invalid action format.")

    match = re.fullmatch(
        r"move_mouse_to\(x\s*=\s*(\d+),\s*y\s*=\s*(\d+)\)",
        actions[0]
    )

    if match is None or actions[1] != "left_click()":
        raise ValueError("Only a mouse movement and click are allowed.")

    x, y = map(int, match.groups())

    width, height = pyautogui.size()

    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Coordinates outside screen boundaries.")

    # Verify that Revit is still the active window.
    active_window = pyautogui.getActiveWindow()

    if (
        active_window is None
        or active_window._hWnd != initial_window_handle
    ):
        raise RuntimeError("Active window changed during processing.")

    if not (
        active_window.left <= x < active_window.right
        and active_window.top <= y < active_window.bottom
    ):
        raise ValueError("Click is outside the Revit window.")

    # Check for significant changes in the screen
    with Image.open(before_path) as before_image:

        current_image = pyautogui.screenshot()

        before = np.array(
            before_image.convert("RGB"), dtype=np.int16
        )

        current = np.array(
            current_image.convert("RGB"), dtype=np.int16
        )

        if before.shape != current.shape:
            raise RuntimeError("Screen resolution changed.")

        difference = np.abs(before - current)

        changed_pixels = np.max(difference, axis=2) > 15

        change_ratio = np.mean(changed_pixels)

        print(f"Screen change: {change_ratio * 100:.4f}%")

        # Check the immediate area surrounding the target
        radius = 50

        target_region = changed_pixels[
            max(0, y-radius):min(height, y+radius),
            max(0, x-radius):min(width, x+radius)
        ]

        target_change = np.mean(target_region)

        print(f"Target change: {target_change * 100:.4f}%")

        if change_ratio > 0.005 or target_change > 0.005:
            current_image.save(output_dir / "changed_screen.png")
            raise RuntimeError("Significant screen change detected.")

        print("Screen validation passed.")

    execute_actions(actions, controller)

    time.sleep(5)

    timings["Action execution"] = perf_counter() - start

    # --------------------------------------------------
    # 8. Capture resulting screenshot
    # --------------------------------------------------

    print("\n--- FINAL SCREENSHOT ---")

    start = perf_counter()

    after_path = screenshots.screenshot_capture(
        str(output_dir),
        "after.png"
    )

    if not after_path:
        raise RuntimeError("Final screenshot capture failed.")

    timings["Final screenshot"] = perf_counter() - start

    # --------------------------------------------------
    # 9. Supervisor
    # --------------------------------------------------

    print("\n--- SUPERVISOR ---")

    start = perf_counter()

    approved_value, reasons = agent.oversee(
        screenshot_path=after_path,
        current_sub_step=current_sub_step,
        executed_actions=[actions]
    )

    timings["Supervisor"] = perf_counter() - start

    # --------------------------------------------------
    # 10. Results
    # --------------------------------------------------

    timings["Full cycle"] = perf_counter() - cycle_start
    timings["Total experiment"] = perf_counter() - total_start

    print("\n" + "=" * 50)
    print("FINAL RESULTS")
    print("=" * 50)

    print(f"\nApproved: {approved_value}")
    print(f"Reasons: {reasons}")

    print("\n--- EXECUTION TIMES ---")

    for name, duration in timings.items():
        print(f"{name:25s}: {duration:8.2f} s")

    results = {
        "task": task_description,
        "model": agent.llm.MODEL_VISION,
        "actions": actions,
        "approved_value": approved_value,
        "reasons": reasons,
        "timings": timings
    }

    with open(
        output_dir / "results.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=4)

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()

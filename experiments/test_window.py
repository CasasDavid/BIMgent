import time
import pyautogui

windows = [
    window
    for window in pyautogui.getAllWindows()
    if "Autodesk Revit" in window.title
]

if not windows:
    raise RuntimeError("Revit not found.")

revit = windows[0]

print(f"Found: {revit.title}")

if revit.isMinimized:
    revit.restore()

pyautogui.press("alt")
revit.activate()

time.sleep(1)

active = pyautogui.getActiveWindow()

if active and active._hWnd == revit._hWnd:
    print("Revit activated successfully.")
else:
    print("Activation failed.")
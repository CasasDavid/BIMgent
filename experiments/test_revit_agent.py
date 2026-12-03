
import ast
import json

from pathlib import Path
from time import perf_counter
from conf.config import Config


def main():

    # 1. Load Revit configuration
    config = Config()
    config.load_env_config("conf/env_config_revit.json")

    from BIMgent.provider.loop_providers.skill_generator_provider import (
        VisionDrivenAgentsProvider
    )

    # 2. Define the task
    task_description = "Activate the Wall creation tool in Revit."

    current_sub_step = {
        "action_name": "Activate Wall tool",
        "action_type": "Vision-Driven",
        "description": task_description
    }

    # 3. Initialize the agent
    agent = VisionDrivenAgentsProvider(task_description)

    print(f"Software: {config.env_short_name}")
    print(f"Prompt directory: {agent.prompt_dir}")

    # 4. Load existing OmniParser results
    screenshot_path = "experiments/output/revit_annotated.png"

    metadata = Path(
        "experiments/output/revit_elements.txt"
    ).read_text(encoding="utf-8")

    # 5. Generate actions
    print("\nGenerating actions...")
    start = perf_counter()

    response = agent.action_generate(
        description=current_sub_step,
        full_path=screenshot_path,
        meta_info=metadata,
        reasons="No previous failed attempts.",
        previous_working_process={}
    )

    # 6. Parse the response
    result = json.loads(response)
    actions = ast.literal_eval(result["actions"])

    # 7. Display generated actions
    print("\n--- GENERATED ACTIONS ---")

    for action in actions:
        print(action)

    print(f"\nElapsed time: {perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()

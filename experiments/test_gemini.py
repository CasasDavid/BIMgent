from conf.config import Config
from time import perf_counter


def main():

    config = Config()
    config.load_env_config("conf/env_config_revit.json")

    from BIMgent.provider.loop_providers.llm_provider import LLMProvider

    llm = LLMProvider()

    image = LLMProvider.read_image(
        "experiments/input/revit.png"
    )

    prompt = """
    Analyze this screenshot.

    Identify:
    1. The software shown.
    2. The currently active tab.
    3. Whether the Wall creation tool is visible.
    4. Whether the Wall creation tool is currently active.
    """

    print("Testing Gemini vision capabilities...")
    print(f"Model: {LLMProvider.MODEL_VISION}")

    start = perf_counter()

    response = llm.call(
        LLMProvider.MODEL_VISION,
        [prompt, image]
    )

    elapsed = perf_counter() - start

    print(f"Response:\n{response}")
    print(f"Response time: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
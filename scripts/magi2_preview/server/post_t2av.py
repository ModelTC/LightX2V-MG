import argparse
import base64
from pathlib import Path

import requests
from loguru import logger


def submit(*, prompt, output, image=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/v1/tasks/video/")
    parser.add_argument("--prompt", default=prompt)
    parser.add_argument("--output", default=output)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image", type=Path, default=image, help="Upload the first frame from a local file.")
    parser.add_argument("--size", type=int, nargs=2)
    parser.add_argument("--infer-steps", type=int)
    parser.add_argument("--refiner-steps", type=int)
    parser.add_argument("--no-refiner", dest="enable_refiner", action="store_false", default=None)
    args = parser.parse_args()

    message = {
        "task": "i2av" if args.image else "t2av",
        "prompt": args.prompt,
        "seed": args.seed,
        "save_result_path": args.output,
    }
    for name in ("size", "infer_steps", "refiner_steps", "enable_refiner"):
        value = getattr(args, name)
        if value is not None:
            message[name] = value
    if args.image:
        message["image_path"] = base64.b64encode(args.image.read_bytes()).decode()
    response = requests.post(args.url, json=message, timeout=60)
    response.raise_for_status()
    result = response.json()
    logger.info(f"response: {result}")
    print(result["task_id"])


if __name__ == "__main__":
    submit(
        prompt="A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound.",
        output="./magi2_preview_t2av.mp4",
    )

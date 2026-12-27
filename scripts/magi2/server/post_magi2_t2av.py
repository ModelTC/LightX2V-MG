import argparse
import base64
import json
from pathlib import Path

import requests
from loguru import logger


def submit(*, prompt, output, image=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/v1/tasks/video/")
    parser.add_argument("--prompt", default=prompt)
    parser.add_argument("--output", default=output)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image", help="First frame accessible to the server.")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--aspect-ratio", default="16:9")
    parser.add_argument("--reference-groups", type=json.loads)
    args = parser.parse_args()

    message = {
        "task": "i2av" if args.image or image else "t2av",
        "prompt": args.prompt,
        "seed": args.seed,
        "save_result_path": args.output,
        "seconds": args.seconds,
        "aspect_ratio": args.aspect_ratio,
    }
    if args.reference_groups is not None:
        message["reference_groups"] = args.reference_groups
    if args.image:
        message["image_path"] = args.image
    elif image:
        message["image_path"] = base64.b64encode(Path(image).read_bytes()).decode()
    response = requests.post(args.url, json=message, timeout=60)
    response.raise_for_status()
    result = response.json()
    logger.info(f"response: {result}")
    print(result["task_id"])


if __name__ == "__main__":
    submit(
        prompt="A golden retriever sprints across wet sand along an ocean shoreline at sunset, ocean waves crashing with natural ambient surf sound.",
        output="./magi2_t2av.mp4",
    )

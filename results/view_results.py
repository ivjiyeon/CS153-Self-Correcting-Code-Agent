import json
from pathlib import Path


def main() -> None:
    results_file = (Path(__file__).parent / "latest" / "base" / "dev"
                    / "reflection_shard0.jsonl")
    with results_file.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    
    for record in records:
        if record["task_id"] == "Mbpp/739":
            print(f"Round: {record['round']}")
            print(json.dumps(record["prompt_messages"], indent=2, ensure_ascii=False))
            print("=" * 80)


if __name__ == "__main__":
    main()
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from creative_agent.skills import SkillRouter


def main() -> None:
    router = SkillRouter()
    queries = [
        "设计一张紫蓝色赛博朋克咖啡店海报",
        "帮我优化图片生成提示词",
        "把这张图做成5秒图生视频",
    ]
    for query in queries:
        matches = router.route(query, top_k=3)
        print(json.dumps({
            "query": query,
            "matches": [match.to_dict() for match in matches],
            "injected_text": router.format_matches(matches),
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

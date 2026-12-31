"""Download all reviews/comments visible to the author for an OpenReview forum.

Usage:
    OR_USER=you@example.com OR_PASS=... .venv/bin/python get_reviews.py <forum_id>

Writes reviews_<forum_id>.json and reviews_<forum_id>.md.
"""
import os
import sys
import json

import openreview


def val(v):
    return v.get("value") if isinstance(v, dict) else v


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    forum_id = sys.argv[1]

    client = openreview.api.OpenReviewClient(
        baseurl="https://api2.openreview.net",
        username=os.environ["OR_USER"],
        password=os.environ["OR_PASS"],
    )

    notes = client.get_all_notes(forum=forum_id)

    out = []
    for n in notes:
        if n.id == forum_id:  # skip the submission itself
            continue
        kind = n.invitations[0].split("/")[-1]  # e.g. Official_Review, Meta_Review
        author = n.signatures[0].split("/")[-1]  # e.g. Reviewer_xY12
        content = {k: val(v) for k, v in n.content.items()}
        out.append({"type": kind, "by": author, "id": n.id,
                    "replyto": n.replyto, "cdate": n.cdate, "content": content})

    with open(f"reviews_{forum_id}.json", "w") as f:
        json.dump(out, f, indent=2)

    with open(f"reviews_{forum_id}.md", "w") as f:
        for r in sorted(out, key=lambda r: (r["type"], r["by"], r["cdate"] or 0)):
            f.write(f"# {r['type']} — {r['by']}\n\n")
            for k, v in r["content"].items():
                f.write(f"## {k}\n\n{v}\n\n")

    print(f"Saved {len(out)} notes to reviews_{forum_id}.json / .md")


if __name__ == "__main__":
    main()

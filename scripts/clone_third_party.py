"""Clone the outside projects listed in third_party.json at the evaluated commits, into
$FLYOVER_DATA/repos/<name>. They are other people's code: read each one (and its licence) before running it.

  python scripts/clone_third_party.py            all of them
  python scripts/clone_third_party.py dopplertrack echolocate
"""
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(names):
    with open(os.path.join(REPO, "third_party.json"), encoding="utf-8") as f:
        projects = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    root = os.path.join(os.environ.get("FLYOVER_DATA") or os.path.join(os.path.expanduser("~"), "flyover-data"),
                        "repos")
    os.makedirs(root, exist_ok=True)
    for name in names or projects:
        p = projects[name]
        dst = os.path.join(root, name)
        if not os.path.exists(dst):
            subprocess.run(["git", "clone", "--filter=blob:none", p["url"], dst], check=True)
        subprocess.run(["git", "-C", dst, "fetch", "--quiet", "origin"], check=False)
        subprocess.run(["git", "-C", dst, "checkout", "--quiet", p["commit"]], check=True)
        print(f"{name}: {dst} @ {p['commit']}  (licence: {p['licence']}; report: {p['report']})")


if __name__ == "__main__":
    main(sys.argv[1:])

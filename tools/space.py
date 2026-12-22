# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub==2.8.0"]
# ///
"""Build or publish a Space snapshot from a reviewed Git revision."""
import argparse
import subprocess
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".derived" / "space"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", metavar="OWNER/NAME")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(OUT / "source.tar.gz"),
                    revision], cwd=ROOT, check=True)
    for path in ["deploy/README.md", "deploy/Dockerfile", "requirements.txt"]:
        (OUT / Path(path).name).write_bytes(subprocess.check_output(
            ["git", "show", f"{revision}:{path}"], cwd=ROOT))
    (OUT / "REVISION").write_text(revision+"\n")
    print(f"Packaged {revision}", flush=True)
    if not args.publish:
        return
    api = HfApi()
    if args.publish.split("/")[0] != api.whoami()["name"]:
        raise ValueError("The active account must own the demo")
    try:
        current = api.space_info(args.publish)
        if current.private or current.sdk != "docker":
            raise ValueError("Expected a public Docker Space")
    except RepositoryNotFoundError:
        api.create_repo(args.publish, private=False, repo_type="space", space_sdk="docker")
    print(api.upload_folder(repo_id=args.publish, repo_type="space", folder_path=OUT,
          allow_patterns=["README.md","Dockerfile","requirements.txt","source.tar.gz","REVISION"],
          commit_message=f"Run Kinetic Studio at {revision[:10]}"))


if __name__ == "__main__":
    main()

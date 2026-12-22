# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub==2.8.0"]
# ///
"""Upload only tested artifacts to new, public, personal model repositories."""
import argparse
from hashlib import sha256
from pathlib import Path
import json

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError

HOME = Path(__file__).resolve().parents[1] / ".derived" / "models"
MODELS = ("kinetic-sprint", "kinetic-parallax", "kinetic-workstation",
          "kinetic-lidar", "kinetic-so101")


def preflight(name):
    path = HOME / name
    hashes = json.loads((path / "manifest.json").read_text())
    hashes["manifest.json"] = sha256((path / "manifest.json").read_bytes()).hexdigest()
    assert set(hashes) == {f.name for f in path.iterdir()}
    for filename, digest in hashes.items():
        file = path / filename
        if file.is_symlink() or not file.is_file() or sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Artifact changed in {name}")
    return hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create-public", action="store_true", required=True)
    p.add_argument("--only", choices=MODELS)
    p.add_argument("--owner", required=True)
    args = p.parse_args()
    models = [args.only] if args.only else MODELS
    bundles = {name: preflight(name) for name in models}
    api = HfApi(endpoint="https://huggingface.co")
    user = api.whoami()["name"]
    if user != args.owner:
        raise RuntimeError("Signed-in account does not match --owner")
    for name, hashes in bundles.items():
        repo = f"{user}/{name}"
        try:
            info = api.model_info(repo)
        except RepositoryNotFoundError:
            info = None
        if info is None:
            api.create_repo(repo, repo_type="model", private=False, exist_ok=False)
            if api.model_info(repo).private is not False:
                raise RuntimeError("Stopped before upload. Public visibility unconfirmed.")
            api.upload_folder(repo_id=repo, folder_path=str(HOME / name),
                              allow_patterns=list(hashes),
                              commit_message="Add analytic predictor, model card and offline example")
        info = api.model_info(repo)
        if info.private is not False:
            raise RuntimeError(f"Refusing to use a private repository at {repo}")
        if {s.rfilename for s in info.siblings} - {".gitattributes"} != set(hashes):
            raise RuntimeError(f"Existing files differ at {repo}. No automatic overwrite.")
        for key, digest in hashes.items():
            local = hf_hub_download(repo, key, revision=info.sha, endpoint=api.endpoint)
            if sha256(Path(local).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"File mismatch in {repo}. No automatic overwrite.")
        print(f"Verified public https://huggingface.co/{repo} {info.sha}", flush=True)


if __name__ == "__main__":
    main()

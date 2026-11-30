"""Verify prepared graph files against a trusted manifest."""
import hashlib
import json


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_bundle(directory, expected_manifest_hash):
    encoded = (directory / "manifest.json").read_bytes()
    if hashlib.sha256(encoded).hexdigest() != expected_manifest_hash:
        raise ValueError(f"unexpected manifest in {directory}")
    manifest = json.loads(encoded)
    for name, expected in manifest["files"].items():
        if file_hash(directory / name) != expected:
            raise ValueError(f"unexpected digest for {directory / name}")
    return manifest

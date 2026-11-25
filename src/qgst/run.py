"""Track and validate the inputs and completed outputs of an experiment run."""

import os
import platform
from contextlib import contextmanager
from importlib.metadata import version

from qgst.artifacts import read_json, sha256, write_json

if os.name == "nt":
    import msvcrt
else:
    import fcntl

MANIFEST = "manifest.json"
SINGLE_QUBIT = "single_qubit"
TWO_QUBIT = "two_qubit"


def environment():
    """Record the Python and dependency versions used by the run."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in ("torch", "torch-geometric", "pygsti", "numpy", "matplotlib")},
    }


@contextmanager
def _lock(run):
    # An OS lock is released automatically even if the process exits mid-stage
    with (run / ".qgst.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Run is in use by another qgst command: {run}") from error
        yield


class Run:
    """Read one run and publish stage completion under its exclusive lock."""

    def __init__(self, path, manifest):
        self.path = path
        self.manifest = manifest

    @property
    def managed(self):
        """Return whether the run has a stage manifest."""
        return self.manifest is not None

    @property
    def experiment(self):
        """Return the experiment kind for a managed run."""
        return self.manifest["experiment"] if self.managed else None

    def has_stage(self, stage):
        """Return whether a managed run records the stage as complete."""
        return self.managed and stage in self.manifest["stages"]

    def _verify(self, name, digest):
        path = self.path / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Run artifact is missing or its checksum differs: {path}")

    def require(self, *stages):
        """Verify stage outputs and their upstream files before consuming them."""
        if not self.managed:
            metadata = self.path / "environment.json"
            if metadata.is_file():
                digest = read_json(metadata).get("dataset_sha256")
                if digest is not None:
                    self._verify("dataset.json", digest)
            return

        verified = set()
        records = self.manifest["stages"]

        def verify(stage):
            if stage in verified:
                return
            if stage not in records:
                raise ValueError(f"Run stage '{stage}' is incomplete: {self.path}")
            record = records[stage]
            for dependency in record["requires"]:
                verify(dependency)
            for name, digest in record["files"].items():
                self._verify(name, digest)
            verified.add(stage)

        for stage in stages:
            verify(stage)

    @contextmanager
    def stage(self, name, *, requires=(), invalidates=()):
        """Invalidate dependent stages before work and record output checksums on success."""
        self.require(*requires)
        outputs = []
        if not self.managed:
            yield outputs
            return
        records = self.manifest["stages"]
        invalid = {name, *invalidates}
        while downstream := {stage for stage, record in records.items()
                             if stage not in invalid and invalid.intersection(record["requires"])}:
            invalid.update(downstream)
        for stage in invalid:
            records.pop(stage, None)
        manifest = self.path / MANIFEST
        # An interrupted rerun must leave any partially replaced outputs marked incomplete
        write_json(manifest, self.manifest)
        yield outputs
        records[name] = {
            "requires": list(requires),
            "files": {path.relative_to(self.path).as_posix(): sha256(path) for path in sorted(outputs)},
        }
        write_json(manifest, self.manifest)

    def write_inputs(self, configuration, dataset, outputs):
        """Save resolved configuration, data, and environment provenance."""
        config_path = self.path / "config.json"
        dataset_path = self.path / "dataset.json"
        environment_path = self.path / "environment.json"
        write_json(config_path, configuration)
        write_json(dataset_path, dataset)
        write_json(environment_path, {**environment(), "dataset_sha256": sha256(dataset_path)})
        outputs.extend((config_path, dataset_path, environment_path))


@contextmanager
def open_run(path, *, experiment=None, initialize=False):
    """Lock an existing run or initialize its manifest in a reserved directory."""
    with _lock(path):
        manifest_path = path / MANIFEST
        if initialize:
            if manifest_path.exists():
                raise ValueError(f"Run already initialized: {path}")
            manifest = {"schema": 1, "experiment": experiment, "stages": {}}
            write_json(manifest_path, manifest)
        elif manifest_path.is_file():
            manifest = read_json(manifest_path)
            if (not isinstance(manifest, dict) or manifest.get("schema") != 1
                    or manifest.get("experiment") not in (SINGLE_QUBIT, TWO_QUBIT)
                    or not isinstance(manifest.get("stages"), dict)):
                raise ValueError(f"Unsupported run manifest: {manifest_path}")
            if experiment is not None and manifest["experiment"] != experiment:
                raise ValueError(f"Expected {experiment} run: {path}")
        else:
            manifest = None
        yield Run(path, manifest)

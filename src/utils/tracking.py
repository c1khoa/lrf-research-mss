"""MLflow logging of a training run or an evaluation (configs/train.yaml: mlflow), e.g. to DagsHub.

    tracker = Tracker(cfg, log)                     # mlflow.enabled false -> every call is a no-op
    tracker.start(name, tags, params, id_file)      # id_file: resume into the same MLflow run
    tracker.metrics({"train/loss": 0.1}, step)
    tracker.files(["runs/x/best.pt"], "checkpoints")
    tracker.tree("runs/x/figures/epoch_001", "figures/epoch_001")   # only mlflow.upload_ext files
    tracker.end("FINISHED")

Credentials never come from the config: MLflow reads MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD from
the environment (DagsHub: user name + access token; on Kaggle put them in Secrets). Tracking switches itself off
for the run, which goes on with everything on disk, when: the package is missing; the URL is a server,
mlflow.require_credentials is true and a variable is not set (no network call); the server rejects the
credentials or cannot be reached at start. A later failing call (network) prints one line and returns.
"""
import os

from utils.config import need, project_path


def flatten(cfg, prefix=""):
    """{"a": {"b": 1}} -> {"a.b": 1}: one MLflow param per config key."""
    out = {}
    for k, v in cfg.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def metric_name(name):
    """MLflow metric keys allow letters, digits, _ - . / and spaces: anything else becomes _ (run:x -> run_x)."""
    return "".join(c if c.isalnum() or c in "_-./ " else "_" for c in name)


class Tracker:
    def __init__(self, cfg, log):
        self.log, self.on, self.run_id = log, bool(need(cfg, "mlflow.enabled")), None
        if not self.on:
            return
        try:
            import mlflow  # only when enabled: runs without MLflow need no extra package
        except ImportError:
            self.on = False
            log.info("  mlflow: package not installed (pip install mlflow-skinny), tracking off for this run")
            return
        self.mlflow = mlflow
        uri = str(need(cfg, "mlflow.tracking_uri"))
        self.uri = uri if "://" in uri else "file:" + project_path(uri)    # a path: local store, relative to the project
        if "://" not in uri:
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # MLflow 3 refuses a folder store without it
        self.experiment = need(cfg, "mlflow.experiment")
        self.ext = tuple(need(cfg, "mlflow.upload_ext"))
        self.error = ""
        missing = [k for k in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD") if not os.environ.get(k)]
        if "://" in uri and need(cfg, "mlflow.require_credentials") and missing:
            self.on = False                                             # checked before any network call
            log.info(f"  mlflow: {' / '.join(missing)} not set, tracking off for this run (results are on disk)")

    def _safe(self, what, fn, *args, **kw):
        if not self.on:
            return None
        try:
            return fn(*args, **kw)
        except Exception as e:  # noqa: BLE001 -- logging must never stop a run
            self.error = str(e)
            self.log.info(f"  mlflow: {what} failed ({type(e).__name__}: {str(e).splitlines()[0][:120]})")
            return None

    def start(self, name, tags, params, id_file=None):
        """New MLflow run, or the one whose id is in id_file (resume: params are already there). If the server
        cannot be reached, tracking is switched off for this run."""
        if not self.on:
            return

        def go():
            mf = self.mlflow
            mf.set_tracking_uri(self.uri)
            old = open(id_file).read().strip() if id_file and os.path.exists(id_file) else None
            if old:
                run = mf.start_run(run_id=old)
            else:
                mf.set_experiment(self.experiment)
                run = mf.start_run(run_name=name, tags={k: str(v) for k, v in tags.items()})
                mf.log_params({k: str(v) for k, v in params.items()})
                if id_file:
                    with open(id_file, "w") as f:
                        f.write(run.info.run_id)
            return run.info.run_id, bool(old)

        got = self._safe("start", go)
        if got is None:
            self.on = False
            if any(f"error code {c}" in self.error for c in (401, 403)):
                why = "credentials rejected (check user / token and access to the repo)"
            elif "error code 404" in self.error:
                why = f"no MLflow server at {self.uri} (check mlflow.tracking_uri, DagsHub: ends in .mlflow)"
            else:
                why = "server not reachable"
            self.log.info(f"  mlflow: {why}, tracking off for this run (results are still on disk)")
            return
        self.run_id, resumed = got
        self.log.info(f"  mlflow: {'resumed' if resumed else 'new'} run {self.run_id} · {self.experiment} · "
                      f"{self.uri}")

    def describe(self):
        return f"{self.experiment} · run {self.run_id} · {self.uri}" if self.on else "off"

    def metrics(self, values, step):
        self._safe("metrics", self.mlflow.log_metrics if self.on else None,
                   {metric_name(k): float(v) for k, v in values.items()}, step=step)

    def files(self, paths, artifact_path=None):
        if not self.on:                                                 # self.mlflow is unset when disabled
            return
        for p in paths:
            if os.path.exists(p):
                self._safe(f"upload {os.path.basename(p)}", self.mlflow.log_artifact, p, artifact_path)

    def tree(self, folder, artifact_path=None):
        """Every file of folder whose extension is in mlflow.upload_ext, keeping the sub-folders."""
        if not self.on or not os.path.isdir(folder):
            return
        for root, _, names in os.walk(folder):
            keep = [os.path.join(root, n) for n in sorted(names) if n.endswith(self.ext)]
            rel = os.path.relpath(root, folder).replace(os.sep, "/")
            sub = None if rel == "." else rel
            self.files(keep, "/".join(p for p in (artifact_path, sub) if p) or None)

    def end(self, status):
        self._safe("end", self.mlflow.end_run if self.on else None, status)

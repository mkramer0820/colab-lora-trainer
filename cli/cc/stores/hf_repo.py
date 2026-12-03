"""hf://<user>/<repo>[/path]: a PRIVATE Hugging Face model repo. The VM pushes checkpoints, optimizer.pt, samples, status.json and
train.log to <path>/<run>/ and pulls the resume/eval checkpoints from it (token already on the VM). The PC only lists and checks
(huggingface_hub). UNVERIFIED on a real VM."""
from .base import Adapter, StoreError


class HfRepo(Adapter):
    kind = "hf_repo"

    def _api(self):
        from .. import common as C
        try:
            from huggingface_hub import HfApi
        except ImportError:
            raise StoreError("huggingface_hub is not installed on this PC: pip install huggingface_hub")
        tok = C.hf_token()
        if not tok:
            raise StoreError("HF_TOKEN missing (.env)")
        return HfApi(token=tok)

    def folder(self, run):
        return (self.loc.prefix + "/" if self.loc.prefix else "") + run

    def check(self):
        """Repo reachable and PRIVATE. A repo that does not exist yet is fine: the VM uploader creates it private."""
        try:
            api = self._api()
        except StoreError as e:
            return False, str(e)
        try:
            info = api.repo_info(self.loc.repo, repo_type="model")
        except Exception as e:
            name = type(e).__name__
            if "NotFound" in name or "404" in str(e):
                return True, f"{self.loc.repo}: does not exist yet, the VM creates it PRIVATE"
            return False, f"{self.loc.repo}: {name}: {str(e)[:160]}"
        if getattr(info, "private", None) is False:
            return False, f"{self.loc.repo} is PUBLIC: refusing to put checkpoints there (make it private on huggingface.co)"
        return True, f"{self.loc.repo}: private, reachable"

    def list(self, run):
        """{file relative to the run folder: size}. {} when the repo or the run folder does not exist (a new run).
        Any other failure raises StoreError: an unknown state must never look like 'no checkpoints' (that would retrain from 0)."""
        api = self._api()
        base = self.folder(run)
        try:
            out = {}
            for e in api.list_repo_tree(self.loc.repo, path_in_repo=base, recursive=True):
                size = getattr(e, "size", None)
                if size is not None:
                    out[e.path[len(base) + 1:]] = size
            return out
        except Exception as e:
            name = type(e).__name__
            if "NotFound" in name or "404" in str(e):
                return {}
            raise StoreError(f"{self.loc.raw}: could not list {base}: {name}: {str(e)[:160]}")

    def vm_fetch_call(self, run, fname, size, opt):
        return f"fetch_from_hub({self.loc.repo!r}, {run!r}, {fname!r}, {size!r}, opt={opt!r}, prefix={self.loc.prefix!r})"

    def vm_sync_call(self, run, steps):
        return f"hub_sync_start({run!r}, {self.loc.repo!r}, steps={steps!r}, prefix={self.loc.prefix!r})"

"""Test helper for scripts/test_cc_*.py: one object `cc` that reads and patches names in whichever cli/cc module owns them
(common = settings/log, colab = transport, train, session, evalrun, checks) plus the entry module cc_train (go, main).

    from cc_testkit import cc
    cc.vm = fake            # patches cc.colab.vm, which every other module calls as co.vm(...)
    cc.NAME = "run"         # patches cc.common.NAME
"""
import importlib, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
_NAMES = ("common", "colab", "train", "session", "evalrun", "checks")
_MODS = [importlib.import_module(f"cc.{n}") for n in _NAMES] + [importlib.import_module("cc_train")]


class _Proxy:
    def _owner(self, name):
        for m in _MODS:
            if name in m.__dict__:
                obj = m.__dict__[name]
                if not callable(obj) or getattr(obj, "__module__", None) == m.__name__ or isinstance(obj, type(sys)):
                    return m
        for m in _MODS:                      # imported names (Path, time, ...): any module that has it
            if name in m.__dict__:
                return m
        return None

    def __getattr__(self, name):
        m = self._owner(name)
        if m is None:
            raise AttributeError(name)
        return getattr(m, name)

    def __setattr__(self, name, value):
        setattr(self._owner(name) or _MODS[0], name, value)


# Tests must never reach the user's real HF repo: start every test with a plan that has no location at all (a test that needs
# locations sets cc.PLAN itself, with fake adapters/APIs).
import cc.stores as _stores
importlib.import_module("cc.common").PLAN = _stores.make_plan(drive=False, hub_repo="", order=["upload"])

cc = _Proxy()

"""helm-run, with run folders that Windows accepts (30/11/2026): HELM names each run folder after its run spec
("medcalc_bench:model=clinicone_qwen3-4b-instruct-2507"), and ":" is not allowed in Windows file names. The run folder
gets ":" (and the other characters Windows refuses) replaced by "~"; the run spec inside (run_spec.json) keeps its name.
Same arguments as helm-run."""
import os
import re
import signal
import sys

# Windows (01/12/2026): helm/benchmark/metrics/code_metrics_helper.py calls signal.signal(signal.SIGALRM, ...) at import,
# and every metric imports it; Windows has no SIGALRM / alarm. Stand-ins so the import works; the code-execution metrics
# that rely on the alarm are not used by the 7 MedHELM benchmarks run here.
if not hasattr(signal, "SIGALRM"):
    signal.SIGALRM = signal.SIGTERM
if not hasattr(signal, "alarm"):
    signal.alarm = lambda seconds: 0

# Windows (01/12/2026, 2nd): medbullets_scenario.py calls csv.field_size_limit(sys.maxsize), which overflows a C long on
# Windows; clamp it to the largest value Windows accepts.
import csv  # noqa: E402
_field_size_limit = csv.field_size_limit
csv.field_size_limit = lambda *a: _field_size_limit(*[min(x, 2 ** 31 - 1) for x in a])

from helm.benchmark import runner as _runner

_BAD = re.compile(r'[<>:"|?*]')


def _get_run_path(self, run_spec):
    return os.path.join(self.runs_path, _BAD.sub("~", run_spec.name))


_runner.Runner._get_run_path = _get_run_path

if __name__ == "__main__":
    from helm.benchmark.run import main
    sys.exit(main())

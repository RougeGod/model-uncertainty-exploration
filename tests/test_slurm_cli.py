"""Verification tests for the cluv-based launcher (slurm/ package, run.sbatch, cluv config)."""

import os
import shutil
import stat
import subprocess
import tomllib
from pathlib import Path

import pytest

from slurm import grid, queue
from slurm.experiments import EXPERIMENTS

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_SBATCH = REPO_ROOT / "slurm" / "run.sbatch"

with open(REPO_ROOT / "pyproject.toml", "rb") as _f:
    CLUV = tomllib.load(_f)["tool"]["cluv"]


def pending(step: str):
    return pytest.mark.xfail(strict=True, reason=f"plan step not done yet: {step}")


# --------------------------------------------------------------------------- results layout


def test_log_dir_is_under_repo_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(grid, "REPO_ROOT", tmp_path)
    exp = EXPERIMENTS["classic_grid"]
    assert exp.log_dir(3) == tmp_path / "runs" / "classic_grid" / "task_0003"


def test_completed_tasks_are_read_where_cluv_sync_fetches_them(monkeypatch, tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.cluv]\nresults_path = "$SCRATCH/mue/runs"\n'
        f'[tool.cluv.local]\nenv = {{ SCRATCH = "{tmp_path}/scratch" }}\n'
    )
    monkeypatch.setenv("SCRATCH", "/cluster/scratch")
    monkeypatch.setattr(grid, "REPO_ROOT", tmp_path)
    exp = EXPERIMENTS["small_experiment"]
    fetched = tmp_path / "scratch" / "mue" / "runs" / exp.name
    for task_id in (0, 2):
        (fetched / exp.task_dir_name(task_id)).mkdir(parents=True)
        (fetched / exp.task_dir_name(task_id) / "COMPLETE").touch()

    to_submit, complete, _ = grid.tasks_to_submit(exp, skip_active=False)
    assert (to_submit, complete) == ([1, 3], 2)


def test_local_results_land_in_the_main_checkout(monkeypatch):
    from slurm.grid import local_results_dir

    monkeypatch.setenv("PWD", str(REPO_ROOT))
    main_checkout = REPO_ROOT.parent / "model-uncertainty-exploration"
    assert local_results_dir().resolve() == main_checkout / "runs"


@pytest.mark.parametrize("name", sorted(EXPERIMENTS))
def test_every_task_builds_main_argv(name):
    exp = EXPERIMENTS[name]
    for task_id in range(exp.num_tasks):
        argv = grid._main_argv(exp, task_id)
        assert argv[0] == "main.py"
        assert argv[argv.index("--log-dir") + 1] == str(exp.log_dir(task_id))


# --------------------------------------------------------------------------- submit command


def test_submit_command_uses_cluv():
    from slurm.__main__ import _submission_command

    exp = EXPERIMENTS["classic_grid"]
    label = exp.configs[0].label
    argv = _submission_command(exp, label, [0, 3, 7], cluster="first")

    assert argv[:3] == ["cluv", "submit", "first"]
    # run.sbatch reads the experiment name from its first argument.
    assert argv[-2:] == ["--", exp.name]
    flags = argv[3:-2]
    # No positional job script: cluv uses [tool.cluv] job_script_path.
    assert all(f.startswith("--") for f in flags), flags
    assert f"--job-name={grid.job_name(exp, label)}" in flags
    assert f"--time={exp.time_limit}" in flags
    # classic_grid uses each cluster's default memory, so no CLI memory request.
    assert not any(f.startswith("--mem") for f in flags)
    assert "--array=0,3,7" in flags
    assert "--parsable" in flags
    assert "--no-fetch-results" in flags
    # Accounts, GPUs and the environment come from [tool.cluv] config, not the CLI.
    for banned in ("--account", "--export", "--gres", "--gpus", "--vram"):
        assert not any(f.startswith(banned) for f in flags), banned


@pending("cluv --vram")
def test_submit_command_lets_cluv_pick_gpus_by_vram():
    from slurm.__main__ import _submission_command

    exp = EXPERIMENTS["small_experiment"]
    argv = _submission_command(exp, exp.configs[0].label, [0], cluster="first")
    assert f"--vram={exp.vram_gb}GB" in argv
    assert argv.index("--vram=10GB") < argv.index("--"), (
        "a cluv flag, not a job argument"
    )


@pending("cluv --vram")
def test_config_names_no_mig_slices():
    for name, cluster in CLUV["clusters"].items():
        for args in _allocations(cluster):
            for key in GPU_KEYS:
                assert "g." not in args.get(key, ""), f"{name}: --vram picks slices"


def test_submit_command_asks_for_memory_as_cpus():
    from slurm.__main__ import _submission_command

    exp = EXPERIMENTS["classic_plan_every_cheap_model_long"]
    argv = _submission_command(exp, exp.configs[0].label, [0], cluster="first")
    assert "--cpus-per-task=4" in argv, "128 GB at 32G per CPU"
    assert not any(a.startswith("--mem") for a in argv), (
        "trillium rejects memory requests"
    )


def test_every_cluster_grants_the_same_memory_per_cpu():
    from slurm.__main__ import MEM_PER_CPU_GB

    for name, cluster in CLUV["clusters"].items():
        for args in _allocations(cluster):
            if not name.startswith("trillium"):
                assert args["mem-per-cpu"] == f"{MEM_PER_CPU_GB}G", name


def test_submit_command_can_pin_a_cluster():
    from slurm.__main__ import _submission_command

    exp = EXPERIMENTS["classic_grid"]
    argv = _submission_command(exp, exp.configs[0].label, [1], cluster="vulcan")
    assert argv[:3] == ["cluv", "submit", "vulcan"]


def _submit(
    monkeypatch, tmp_path, exit_codes: list[int]
) -> tuple[int, list[list[str]]]:
    import argparse

    from slurm import __main__ as cli

    log = tmp_path / "calls"
    codes = tmp_path / "codes"
    codes.write_text("\n".join(map(str, exit_codes)) + "\n")
    fake = tmp_path / "bin" / "cluv"
    fake.parent.mkdir()
    fake.write_text(
        "#!/bin/bash\n"
        'if [[ -n "${FAKE_CLUV_LOCK:-}" ]]; then\n'
        '  mkdir "$FAKE_CLUV_LOCK" || exit 9\n'
        "  trap 'rmdir \"$FAKE_CLUV_LOCK\"' EXIT; sleep 0.3\n"
        "fi\n"
        f'echo "$*" >> {log}\n'
        f"code=$(head -n1 {codes}); sed -i 1d {codes}\n"
        'echo 1234; exit "$code"\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(
        cli,
        "tasks_to_submit",
        lambda exp, skip_active: (list(range(exp.num_tasks)), 0, 0),
    )
    args = argparse.Namespace(
        experiment="small_experiment",
        include_active=False,
        dry_run=False,
        cluster="vulcan",
    )
    code = cli._cmd_submit(args, EXPERIMENTS)
    calls = (
        [line.split() for line in log.read_text().splitlines()] if log.exists() else []
    )
    return code, calls


def test_submit_runs_one_cluv_submit_per_label_in_order(monkeypatch, tmp_path):
    code, calls = _submit(monkeypatch, tmp_path, [0, 0])
    assert code == 0
    arrays = [next(a for a in call if a.startswith("--array=")) for call in calls]
    assert arrays == ["--array=0,1", "--array=2,3"]


def test_submits_never_overlap(monkeypatch, tmp_path):
    lock = tmp_path / "lock"
    monkeypatch.setenv("FAKE_CLUV_LOCK", str(lock))
    code, calls = _submit(monkeypatch, tmp_path, [0, 0])
    assert code == 0, (
        "concurrent cluv submits race on git fetch in the cluster checkout"
    )
    assert len(calls) == 2


def test_submit_stops_at_first_failed_cluv_submit(monkeypatch, tmp_path):
    code, calls = _submit(monkeypatch, tmp_path, [1, 0])
    assert code == 1
    assert len(calls) == 1


# --------------------------------------------------------------------------- queue detection


def _fake_run(stdout: str, calls: list):
    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    return run


# `cluv sh squeue ... -o %j,%i` output from fir, plus a line from another job and one without
# the cluster prefix, which cluv sh prints for the cluster it runs on.
CLUV_SH_STDOUT = """\
[16:09:41] $ uvx --from=clustershell clush -S --hostfile                sh.py:76
           /tmp/tmpfgh6_c2w.txt squeue --me -r -h -n                            
           cluv-small_experiment-ln_off,cluv-small_experiment-ln_on -o          
           %j,%i                                                                
fir: cluv-small_experiment-ln_on,10625009_2
fir: cluv-small_experiment-ln_on,10625009_3
fir: cluv-small_experiment-ln_off,10625010_0
vulcan: cluv-other_exp,555_7
cluv-small_experiment-ln_off,10625010_1
"""


def test_active_task_ids_reads_every_cluster(monkeypatch):
    calls: list = []
    monkeypatch.setattr(queue.subprocess, "run", _fake_run(CLUV_SH_STDOUT, calls))

    names = {"cluv-small_experiment-ln_off", "cluv-small_experiment-ln_on"}
    assert queue.active_task_ids(names) == {0, 1, 2, 3}
    (cmd,) = calls
    assert cmd[:2] == ["cluv", "sh"]


def test_squeue_arguments_survive_clush_unquoted(monkeypatch):
    calls: list = []
    monkeypatch.setattr(queue.subprocess, "run", _fake_run("", calls))
    queue.active_task_ids(
        {"cluv-small_experiment-ln_off", "cluv-small_experiment-ln_on"}
    )
    for arg in calls[0][2:]:
        assert not any(c in arg for c in " |;&<>"), f"clush passes {arg!r} unquoted"


@pytest.mark.parametrize(
    "outcome",
    [
        FileNotFoundError("cluv"),
        subprocess.CalledProcessError(1, "cluv", "", "squeue: error"),
        subprocess.CompletedProcess(
            "cluv", 0, "Not currently connected to any cluster. Use `cluv login`.\n", ""
        ),
    ],
)
def test_active_task_ids_fails_when_a_queue_is_unreadable(monkeypatch, outcome):
    def run(cmd, **kwargs):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(queue.subprocess, "run", run)
    with pytest.raises(queue.QueueCheckFailed):
        queue.active_task_ids({"cluv-classic_grid"})


# --------------------------------------------------------------------------- cluv config


def _allocations(cluster: dict) -> list[dict]:
    args = cluster.get("sbatch_args", {})
    return args if isinstance(args, list) else [args]


GPU_KEYS = ("gpus", "gpus-per-node", "gres")


def test_every_allocation_requests_one_gpu_or_slice():
    for key in (*GPU_KEYS, "mem-per-cpu"):
        assert key not in CLUV["sbatch_args"], (
            f"{key} belongs per cluster: trillium rejects --gpus and memory requests"
        )
    assert "rocky" in CLUV["clusters"]
    for name, cluster in CLUV["clusters"].items():
        for args in _allocations(cluster):
            keys = [k for k in GPU_KEYS if k in args]
            assert len(keys) == 1, f"{name}: no GPU request runs the job on CPU"
            (key,) = keys
            assert "mi300a" not in args[key], f"{name}: mi300a is AMD; JAX needs CUDA"
            if key == "gres":
                assert args["gres"].startswith("shard:"), name
                assert (
                    float(cluster["env"]["XLA_PYTHON_CLIENT_MEM_FRACTION"]) <= 0.25
                ), f"{name}: shards share GPU memory; JAX takes 90% by default"
            if name in ("fir", "nibi"):
                assert ":" in args["gpus"], f"{name} needs a GPU model"
            if name == "tamia":
                assert args == args | {"gpus-per-node": "h100:4"}, (
                    "tamia allocates whole nodes"
                )
            if name.startswith("trillium"):
                assert key == "gpus-per-node", f"{name} rejects --gpus"
                assert not any(k.startswith("mem") for k in args), (
                    f"{name} rejects memory requests"
                )


def test_clusters_that_refuse_home_keep_the_project_on_scratch():
    # killarney: "Submitting jobs from directories residing in /home is not permitted".
    # trillium: "Job output requested to be written to a filesystem not available on
    # compute nodes".
    for name in ("killarney", "trillium", "trillium-gpu"):
        assert CLUV["clusters"][name]["project_dir"].startswith("$SCRATCH/"), name


def test_run_sbatch_has_no_sbatch_directives():
    assert "#SBATCH" not in RUN_SBATCH.read_text()


def test_results_symlink_is_runs():
    assert CLUV["results_symlink"] == "runs"
    assert CLUV["results_path"].endswith("model-uncertainty-exploration/runs")


def test_cluv_owns_the_slurm_log_path():
    for key in ("output", "error"):
        assert key not in CLUV["sbatch_args"], key


def test_default_job_script_is_run_sbatch():
    assert CLUV["job_script_path"] == "slurm/run.sbatch"


def test_project_dirs_name_this_project():
    for name, cluster in CLUV.get("clusters", {}).items():
        project_dir = cluster.get("project_dir", "")
        assert "repos/cluv" not in project_dir, name


# --------------------------------------------------------------------------- run.sbatch

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _executable(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def fake_cluster(tmp_path):
    """A cluv-style project checkout plus fake uv/python, enough to run run.sbatch."""
    project = tmp_path / "project"
    scratch_runs = tmp_path / "scratch" / "runs"
    tmpdir = tmp_path / "slurm_tmpdir"
    bin_dir = tmp_path / "bin"
    for d in (project, scratch_runs, tmpdir, bin_dir):
        d.mkdir(parents=True)

    def git(*args):
        subprocess.run(
            ["git", "-C", str(project), *args], check=True, capture_output=True
        )

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (project / "VERSION").write_text("old\n")
    git("add", "VERSION")
    git("commit", "-qm", "old")
    old_commit = subprocess.run(
        ["git", "-C", str(project), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (project / "VERSION").write_text("new\n")
    git("commit", "-qam", "new")

    (project / "runs").symlink_to(scratch_runs)
    (project / ".venv" / "bin").mkdir(parents=True)
    # Fake interpreter: answers prepare_task with MAIN_ARGS, then records where main ran.
    _executable(
        project / ".venv" / "bin" / "python",
        "#!/bin/bash\n"
        'if [[ "$1" == "-m" ]]; then\n'
        "  echo \"MAIN_ARGS='main.py --exp $3 --task $4'\"\n"
        "else\n"
        '  { echo "args=$*"; echo "pwd=$PWD"; echo "version=$(cat VERSION)";\n'
        '    echo "runs=$(readlink runs)"; } > "$RESULT_FILE"\n'
        "fi\n",
    )
    _executable(bin_dir / "uv", '#!/bin/bash\necho "uv $*" >> "$UV_LOG"\n')

    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "SLURM_SUBMIT_DIR": str(project),
        "SLURM_TMPDIR": str(tmpdir),
        "SLURM_ARRAY_TASK_ID": "7",
        "GIT_COMMIT": old_commit,
        "RESULT_FILE": str(tmp_path / "result.txt"),
        "UV_LOG": str(tmp_path / "uv.log"),
    }
    return {
        "project": project,
        "scratch_runs": scratch_runs,
        "tmpdir": tmpdir,
        "env": env,
        "result": tmp_path / "result.txt",
        "uv_log": tmp_path / "uv.log",
    }


def _run_sbatch(env, *args):
    return subprocess.run(
        ["bash", str(RUN_SBATCH), *args],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        cwd=env["SLURM_SUBMIT_DIR"],
    )


@needs_git
def test_run_sbatch_runs_task_from_clone_at_commit(fake_cluster):
    proc = _run_sbatch(fake_cluster["env"], "classic_grid")
    assert proc.returncode == 0, proc.stderr + proc.stdout

    result = dict(
        line.split("=", 1) for line in fake_cluster["result"].read_text().splitlines()
    )
    workdir = fake_cluster["tmpdir"] / "project"
    assert result["args"] == "main.py --exp classic_grid --task 7"
    assert Path(result["pwd"]).resolve() == workdir.resolve()
    assert result["version"] == "old"  # GIT_COMMIT, not the checkout's HEAD
    assert Path(result["runs"]).resolve() == fake_cluster["scratch_runs"].resolve()
    assert "sync --frozen" in fake_cluster["uv_log"].read_text()


@needs_git
@pytest.mark.parametrize(
    "unset, message",
    [
        ("SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_ID"),
        ("SLURM_TMPDIR", "SLURM_TMPDIR"),
        ("GIT_COMMIT", "GIT_COMMIT"),
    ],
)
def test_run_sbatch_requires_slurm_and_cluv_env(fake_cluster, unset, message):
    env = dict(fake_cluster["env"])
    del env[unset]
    proc = _run_sbatch(env, "classic_grid")
    assert proc.returncode != 0
    assert message in proc.stderr + proc.stdout
    assert not fake_cluster["result"].exists()


@needs_git
def test_run_sbatch_requires_experiment(fake_cluster):
    proc = _run_sbatch(fake_cluster["env"])
    assert proc.returncode != 0
    assert "EXPERIMENT" in proc.stderr
    assert not fake_cluster["result"].exists()


@needs_git
def test_run_sbatch_refuses_real_runs_directory(fake_cluster):
    runs = fake_cluster["project"] / "runs"
    runs.unlink()
    runs.mkdir()
    proc = _run_sbatch(fake_cluster["env"], "classic_grid")
    assert proc.returncode != 0
    assert "runs symlink" in proc.stdout
    assert not fake_cluster["result"].exists()


@needs_git
def test_run_sbatch_requires_venv(fake_cluster):
    shutil.rmtree(fake_cluster["project"] / ".venv")
    proc = _run_sbatch(fake_cluster["env"], "classic_grid")
    assert proc.returncode != 0
    assert "cluv sync" in proc.stdout
    assert not fake_cluster["result"].exists()

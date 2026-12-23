#!/usr/bin/env python
"""Per-node driver: run many `python -m campari.decam.staging` processes, one exposure each.

Which shards count as done is decided by the staging module's own identity (recipe, fake plan, target list, CCD
selection; campari.decam.staging.make_identity and shard_identity), imported from the same code the children run:

- every recorded attribute matches: done;
- an attribute the shard does not have (older code wrote it) is not compared: done, and counted as such;
- a recorded attribute differs: mismatch. Reported, left alone, unless --restage-mismatched;
- unreadable shard, or (with --fake-plan) missing fake truth: staged again.

A snapshot older than make_identity has no identity to compare, and any existing shard counts as done.

Work distribution: every exposure that is not done is taken with an atomically
created claim file (<log-dir>/claims/<expnum>.c<gen>) that the owning driver touches every minute, so any number
of drivers and jobs can share one output directory, and a claim abandoned by a dead node is taken over after
--stale-sec. --slice i/n gives a driver a primary share (rows i, i+n, ... of the list); with --steal it goes on
to other shares when its own is finished.

Exit code: 0; 2 if the infrastructure fails; 3 if mismatched shards were left alone; 4 if the recipe id is not
--expected-recipe. Failed exposures are counted and reported, not fatal. A failure marker records the code
snapshot: under another snapshot the exposure is tried again, whatever its number of attempts.
"""

import argparse
import csv
import os
import pathlib
import resource
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time

MODULE = "campari.decam.staging"
MAX_ATTEMPTS = 3              # failed exposures are not retried after this many runs (see --retry-failed)
ABORT_AFTER = 20              # this many failures and not one success means the setup is broken
FIRST_WAVE_SEC = 300          # launches this early ignore the deadline guard
BEAT_SEC = 60
MIN_AVAILABLE_GB = 30         # no new process below this much free node memory


def read_expnums(path, limit=None):
    with open(path, newline="") as f:
        expnums = [int(row["expnum"]) for row in csv.DictReader(f)]
    if len(set(expnums)) != len(expnums):
        raise ValueError(f"{path}: duplicate expnum")
    return expnums[:limit] if limit else expnums


def parse_slice(text):
    i, n = (int(v) for v in text.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad slice {text}: need 0 <= i < n")
    return i, n


def queue_order(expnums, slc, steal):
    """(primary share, order in which this driver tries exposures)."""
    i, n = slc
    own = expnums[i::n]
    if not steal or n == 1:
        return own, list(own)
    rest = [e for k in range(1, n) for e in expnums[(i + k) % n::n][::-1]]   # from the far end of each share
    return own, own + rest


class Identity:
    """What a shard of this run must hold, by the staging code's own rules."""

    def __init__(self, args):
        from campari.decam import staging     # in this process: one import, the same code as the children

        self.staging = staging
        path = pathlib.Path(staging.__file__).resolve()
        self.snapshot = path.parents[2].name
        recipe = staging.Recipe.from_yaml(args.recipe) if args.recipe else staging.Recipe()
        self.recipe_id = recipe.id
        print(f"campari {path}\nrecipe {self.recipe_id}", flush=True)
        self.wanted = None
        if not hasattr(staging, "make_identity"):
            if args.fake_plan or args.restage_mismatched:
                raise RuntimeError(f"{self.snapshot} predates --fake-plan and --restage-mismatched")
            print("identity not checked (this snapshot predates it): an existing shard counts as done", flush=True)
            return
        targets = staging.tg.read_targets(args.targets)
        plan = staging.fakes.read_plan(args.fake_plan) if args.fake_plan else None
        staging.check_fakes(targets, plan)
        if plan is not None and len(plan.table) != (targets["kind"] == "fake").sum():
            raise ValueError("fakes of the plan are missing from the target list")
        self.wanted = staging.make_identity(recipe, targets, plan, args.detectors)
        print("identity " + ", ".join(f"{k}={v or 'none'}" for k, v in self.wanted.items()), flush=True)

    def classify(self, out_dir, expnum):
        """(state, attributes concerned): missing, done, done_unrecorded, mismatch, unreadable or no_truth."""
        shard = out_dir / f"shard_{expnum}.h5"
        if not shard.exists():
            return "missing", ()
        if self.wanted is None:
            return "done", ()
        found = self.staging.shard_identity(shard)
        if found is None:
            return "unreadable", ()
        unrecorded = tuple(k for k in self.wanted if found[k] == "unknown")
        differs = tuple(k for k in self.wanted if k not in unrecorded and found[k] != self.wanted[k])
        if differs:
            return "mismatch", differs
        if self.wanted["fake_plan"]:
            truth = out_dir / "fakes" / f"faketruth_{expnum}.parquet"
            if self.staging.truth_identity(truth) != (self.wanted["recipe"], self.wanted["fake_plan"]):
                # A shard that records no plan and has no truth was staged without fakes.
                return ("mismatch", ("fake_plan",)) if "fake_plan" in unrecorded else ("no_truth", ())
        return ("done_unrecorded", unrecorded) if unrecorded else ("done", ())


def is_done(state):
    return state in ("done", "done_unrecorded")


def needs_staging(state, restage_mismatched):
    return state in ("missing", "unreadable", "no_truth") or (state == "mismatch" and restage_mismatched)


def summarise_states(states):
    """One line for {expnum: (state, attributes)}, and one for each kind of mismatch."""
    count = {s: sum(v[0] == s for v in states.values())
             for s in ("done", "done_unrecorded", "mismatch", "unreadable", "no_truth", "missing")}
    lines = [f"{count['done'] + count['done_unrecorded']}/{len(states)} done ({count['done_unrecorded']} of them "
             f"accepted with attributes not recorded), {count['missing']} without a shard, "
             f"{count['mismatch']} MISMATCHED, {count['unreadable']} unreadable, {count['no_truth']} lack fake truth"]
    for keys in sorted({v[1] for v in states.values() if v[0] == "mismatch"}):
        which = sorted(e for e, v in states.items() if v == ("mismatch", keys))
        lines.append(f"MISMATCH in {', '.join(keys)}: {len(which)} shards, e.g. {which[:10]}")
    return "\n".join(lines)


def available_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    return float("inf")


class Claims:
    """Claim files <root>/<expnum>.c<gen>; creation with O_EXCL has exactly one winner."""

    def __init__(self, root, owner, stale_sec):
        self.root, self.owner, self.stale_sec = pathlib.Path(root), owner, stale_sec
        self.held = {}

    def scan(self):
        """{expnum: (highest generation, path)}."""
        found = {}
        with os.scandir(self.root) as entries:
            for entry in entries:
                name, _, gen = entry.name.partition(".c")
                if name.isdigit() and gen.isdigit() and int(gen) >= found.get(int(name), (-1, None))[0]:
                    found[int(name)] = (int(gen), entry.path)
        return found

    def take(self, expnum, seen):
        gen = 0
        if expnum in seen:
            old, path = seen[expnum]
            try:
                if time.time() - os.stat(path).st_mtime < self.stale_sec:
                    return False
            except FileNotFoundError:
                pass                      # released since the scan
            gen = old + 1
        path = self.root / f"{expnum}.c{gen}"
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
        except FileExistsError:
            return False
        os.write(fd, f"{self.owner}\n".encode())
        os.close(fd)
        self.held[expnum] = (path, gen)
        return True

    def beat(self):
        for path, _ in self.held.values():
            try:
                os.utime(path)
            except FileNotFoundError:
                pass

    def release(self, expnum):
        path, gen = self.held.pop(expnum)
        for g in range(gen + 1):
            (self.root / f"{expnum}.c{g}").unlink(missing_ok=True)


def read_failure(path):
    """(run id, number of attempts, code snapshot or None) of a failure marker, or None."""
    try:
        words = path.read_text().split()
        snapshot = words[2][len("snapshot="):] if len(words) > 2 and words[2].startswith("snapshot=") else None
        return words[0], int(words[1]), snapshot
    except (FileNotFoundError, ValueError, IndexError):
        return None


def blocked_by_failure(failure, run_id, snapshot, retry_failed):
    if failure is None or failure[2] != snapshot:     # other code: try again
        return False
    return failure[0] == run_id or (failure[1] >= MAX_ATTEMPTS and not retry_failed)


class Driver:
    def __init__(self, args, identity):
        self.args, self.identity = args, identity
        self.states = {}              # expnum -> (state, attributes), for shards seen to exist
        self.mismatched_in_child = set()
        self.out_dir = pathlib.Path(args.out_dir).resolve()
        self.log_dir = pathlib.Path(args.log_dir).resolve()
        self.exposures = pathlib.Path(args.exposures).resolve()
        self.targets = pathlib.Path(args.targets).resolve()
        self.run_id = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or f"pid{os.getpid()}"
        self.tag = f"{socket.gethostname()}.{os.environ.get('SLURM_JOB_ID', os.getpid())}"
        self.tmp_root = pathlib.Path(args.tmp_root) / f"smpstage_{self.tag}"
        self.claims = Claims(self.log_dir / "claims", self.tag, args.stale_sec)
        self.running = {}             # expnum -> (Popen, log handle, start time)
        self.durations = []
        self.min_available = float("inf")
        self.n_ok = self.n_failed = 0
        self.stop = False

    # ------------------------------------------------------------------------------------------------
    def shard(self, expnum):
        return self.out_dir / f"shard_{expnum}.h5"

    def command(self, expnum, tmpdir):
        cmd = [sys.executable, "-s", "-m", MODULE, "--exposures", str(self.exposures), "--targets", str(self.targets),
               "--out-dir", str(self.out_dir), "--expnum", str(expnum), "--tmpdir", str(tmpdir)]
        if self.args.detectors:
            cmd += ["--detectors", *self.args.detectors]
        if self.args.recipe:
            cmd += ["--recipe", str(pathlib.Path(self.args.recipe).resolve())]
        if self.args.catalogue_cache:
            cmd += ["--catalogue-cache", str(self.args.catalogue_cache)]
        if self.args.fake_plan:
            cmd += ["--fake-plan", str(pathlib.Path(self.args.fake_plan).resolve())]
        if self.args.restage_mismatched:
            cmd += ["--restage-mismatched"]
        return cmd

    def preflight(self):
        for d in (self.out_dir, self.log_dir / "claims", self.log_dir / "failed", self.log_dir / "exposures",
                  self.log_dir / "summary", self.tmp_root):
            d.mkdir(parents=True, exist_ok=True)
        for d in (self.out_dir, self.log_dir):
            probe = d / f".write_probe.{self.tag}"
            probe.write_text("ok")
            probe.unlink()
        for name in ("CALIBRATION_ROOT", "SFFT_ROOT"):
            if not os.path.isdir(os.environ.get(name, "")):
                raise RuntimeError(f"{name} is unset or not a directory")
        for name in ("psfex", "sex"):
            if not shutil.which(name):
                raise RuntimeError(f"{name} not on PATH")
        import decam_cosmology
        import h5py       # noqa: F401
        import pyarrow    # noqa: F401
        print(f"decam_cosmology {decam_cosmology.__file__}", flush=True)

    def record(self, expnum, status, seconds):
        line = f"{expnum}\t{status}\t{seconds:.0f}\t{time.strftime('%Y-%m-%dT%H:%M:%S')}\n"
        fd = os.open(self.log_dir / "summary" / f"{self.tag}.tsv", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o664)
        os.write(fd, line.encode())
        os.close(fd)

    def may_launch(self, started):
        if not self.args.deadline or time.time() - started < FIRST_WAVE_SEC:
            return True
        per_exposure = self.args.exposure_min * 60
        if len(self.durations) >= 3:
            per_exposure = 1.2 * statistics.median(self.durations)
        return self.args.deadline - time.time() > per_exposure

    def next_exposure(self, order):
        """Claim the next exposure that needs staging, is not blocked by a failure and is not held elsewhere."""
        present = set(os.listdir(self.out_dir))
        seen = self.claims.scan()
        restage = self.args.restage_mismatched
        for expnum in order:
            if expnum in self.running or expnum in self.mismatched_in_child:
                continue
            if self.shard(expnum).name in present:
                if expnum not in self.states:
                    self.states[expnum] = self.identity.classify(self.out_dir, expnum)
                if not needs_staging(self.states[expnum][0], restage):
                    continue
            if blocked_by_failure(read_failure(self.log_dir / "failed" / str(expnum)), self.run_id,
                                  self.identity.snapshot, self.args.retry_failed):
                continue
            if not self.claims.take(expnum, seen):
                continue
            state = self.identity.classify(self.out_dir, expnum)     # may have changed since it was looked at
            if not needs_staging(state[0], restage):
                self.states[expnum] = state
                self.claims.release(expnum)
                continue
            return expnum
        return None

    def launch(self, expnum):
        tmpdir = self.tmp_root / str(expnum)
        tmpdir.mkdir(exist_ok=True)
        log = open(self.log_dir / "exposures" / f"{expnum}.log", "a")
        log.write(f"=== {time.strftime('%Y-%m-%dT%H:%M:%S')} {self.tag}\n")
        log.flush()
        proc = subprocess.Popen(self.command(expnum, tmpdir), stdout=log, stderr=subprocess.STDOUT, cwd=tmpdir,
                                env={**os.environ, "TMPDIR": str(tmpdir)}, start_new_session=True)
        self.running[expnum] = (proc, log, time.time())

    @staticmethod
    def signal_group(proc, sig):
        try:
            os.killpg(proc.pid, sig)     # takes sex and psfex with it
        except ProcessLookupError:
            pass

    def finish(self, expnum, status):
        """Clean up after a child that has ended (status None: judge from its result)."""
        proc, log, t0 = self.running.pop(expnum)
        seconds = time.time() - t0
        self.signal_group(proc, signal.SIGKILL)      # stray grandchildren
        if status is None:
            if proc.returncode == 0 and self.shard(expnum).exists():
                status = "ok"
            elif proc.returncode == self.identity.staging.__dict__.get("EXIT_MISMATCH"):
                status = "mismatch"
                self.mismatched_in_child.add(expnum)
            else:
                status = f"failed(rc={proc.returncode})"
        self.states.pop(expnum, None)
        log.write(f"=== {status} after {seconds:.0f} s\n")
        log.close()
        shutil.rmtree(self.tmp_root / str(expnum), ignore_errors=True)
        for leftover in self.out_dir.glob(f".shard_{expnum}.h5.tmp.{proc.pid}"):
            leftover.unlink(missing_ok=True)
        marker = self.log_dir / "failed" / str(expnum)
        if status == "ok":
            self.n_ok += 1
            self.durations.append(seconds)
            marker.unlink(missing_ok=True)
        elif status not in ("interrupted", "mismatch"):
            self.n_failed += 1
            previous = read_failure(marker)
            attempts = previous[1] + 1 if previous and previous[2] == self.identity.snapshot else 1
            marker.write_text(f"{self.run_id} {attempts} snapshot={self.identity.snapshot} {status}\n")
        self.record(expnum, status, seconds)
        self.claims.release(expnum)

    def interrupt(self):
        for proc, _, _ in self.running.values():
            self.signal_group(proc, signal.SIGTERM)
        deadline = time.time() + 20
        while time.time() < deadline and any(p.poll() is None for p, _, _ in self.running.values()):
            time.sleep(0.5)
        for expnum in list(self.running):
            proc = self.running[expnum][0]
            if proc.poll() is None:
                self.signal_group(proc, signal.SIGKILL)
                proc.wait()
            self.finish(expnum, "ok" if proc.returncode == 0 and self.shard(expnum).exists() else "interrupted")

    def run(self, order):
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))
        started = last_beat = time.time()
        abort, exhausted, deadline_hit = False, False, False
        try:
            while True:
                self.min_available = min(self.min_available, available_gb())
                for expnum, (proc, _, t0) in list(self.running.items()):
                    if proc.poll() is not None:
                        self.finish(expnum, None)
                    elif time.time() - t0 > self.args.timeout_min * 60:
                        self.signal_group(proc, signal.SIGKILL)
                        proc.wait()
                        self.finish(expnum, "failed(timeout)")
                if self.n_failed >= ABORT_AFTER and not self.n_ok:
                    print(f"ABORT: {self.n_failed} failures and no success", flush=True)
                    abort = self.stop = True
                if self.stop:
                    break
                if len(self.running) < self.args.workers and not exhausted:
                    if not self.may_launch(started):
                        # Re-evaluated every pass: the estimate of the time per exposure improves as
                        # exposures finish, so a launch refused now may be allowed a little later.
                        if not deadline_hit:
                            print("deadline near: no launches for now", flush=True)
                        deadline_hit = True
                        if not self.running:
                            break
                    elif available_gb() > MIN_AVAILABLE_GB:
                        deadline_hit = False
                        expnum = self.next_exposure(order)
                        if expnum is None:
                            exhausted = True
                        else:
                            self.launch(expnum)
                            time.sleep(self.args.stagger)
                            if time.time() - last_beat < BEAT_SEC:
                                continue
                if exhausted and not self.running:
                    break
                if time.time() - last_beat >= BEAT_SEC:
                    self.claims.beat()
                    last_beat = time.time()
                    if exhausted and not deadline_hit:
                        exhausted = False           # a claim of a dead driver may have gone stale meanwhile
                    print(f"{time.strftime('%H:%M:%S')} running {len(self.running)} ok {self.n_ok} failed "
                          f"{self.n_failed} mem_available {available_gb():.0f} GB", flush=True)
                time.sleep(2)
        finally:
            self.interrupt()
            shutil.rmtree(self.tmp_root, ignore_errors=True)
        return 2 if abort else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--exposures", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--recipe")
    p.add_argument("--catalogue-cache", help="directory shared by all staging processes for catalogue cones")
    p.add_argument("--detectors", nargs="+", metavar="CCD",
                   help="stage only these CCDs (tests; the shards are partial, so use a separate --out-dir)")
    p.add_argument("--fake-plan", help="directory written by campari.decam.fakes, passed to staging")
    p.add_argument("--restage-mismatched", action="store_true",
                   help="redo exposures whose shard differs in recipe, fake plan, target list or CCD selection")
    p.add_argument("--expected-recipe", help="refuse to start if the staging recipe id differs")
    p.add_argument("--workers", type=int, default=120, help="concurrent staging processes on this node")
    p.add_argument("--slice", default="0/1", help="i/n: primary share is rows i, i+n, ... of the exposure list")
    p.add_argument("--steal", action="store_true", help="after the primary share, take unclaimed exposures of others")
    p.add_argument("--limit", type=int, help="only the first N rows of the exposure list")
    p.add_argument("--tmp-root", default="/tmp", help="node-local directory for the per-process temporary spaces")
    p.add_argument("--stagger", type=float, default=0.5, help="seconds between launches")
    p.add_argument("--deadline", type=float, default=0, help="end of the job, epoch seconds ($SLURM_JOB_END_TIME)")
    p.add_argument("--exposure-min", type=float, default=40, help="assumed minutes per exposure before measured")
    p.add_argument("--timeout-min", type=float, default=120, help="kill an exposure after this long")
    p.add_argument("--stale-sec", type=float, default=900, help="age at which an untouched claim is taken over")
    p.add_argument("--retry-failed", action="store_true", help=f"retry even after {MAX_ATTEMPTS} failed runs")
    p.add_argument("--dry-run", action="store_true", help="print this driver's share and exit without writing")
    args = p.parse_args(argv)

    expnums = read_expnums(args.exposures, args.limit)
    own, order = queue_order(expnums, parse_slice(args.slice), args.steal)

    try:
        identity = Identity(args)
    except Exception as exc:
        print(f"INFRASTRUCTURE FAILURE loading the staging code or its inputs: {exc!r}", file=sys.stderr, flush=True)
        return 2
    if args.expected_recipe and identity.recipe_id != args.expected_recipe:
        print(f"recipe id {identity.recipe_id}, expected {args.expected_recipe}: refusing to start", file=sys.stderr)
        return 4

    if args.dry_run:
        out = pathlib.Path(args.out_dir)
        states = {e: identity.classify(out, e) for e in own}
        print(f"slice {args.slice}: {len(own)} exposures in share, {args.workers} workers, steal={args.steal}, "
              f"restage_mismatched={args.restage_mismatched}")
        print(summarise_states(states))
        blocked = [e for e in own if needs_staging(states[e][0], args.restage_mismatched) and blocked_by_failure(
            read_failure(pathlib.Path(args.log_dir) / "failed" / str(e)), None, identity.snapshot, args.retry_failed)]
        todo = sum(needs_staging(v[0], args.restage_mismatched) for v in states.values()) - len(blocked)
        print(f"to stage: {todo} ({len(blocked)} more are blocked by {MAX_ATTEMPTS} failed attempts)")
        for e in own:
            print(f"  {e}  {states[e][0]}")
        return 0

    driver = Driver(args, identity)
    try:
        driver.preflight()
    except Exception as exc:
        print(f"INFRASTRUCTURE FAILURE in preflight: {exc!r}", file=sys.stderr, flush=True)
        return 2
    print(f"{driver.tag}: {len(own)} exposures in slice {args.slice}, {args.workers} workers", flush=True)
    t0 = time.time()
    start_available = available_gb()
    code = driver.run(order)
    states = {e: driver.states[e] if is_done(driver.states.get(e, ("",))[0]) else identity.classify(driver.out_dir, e)
              for e in expnums}
    n_marked = sum((driver.log_dir / "failed" / str(e)).exists() for e in expnums)
    print(f"TALLY {driver.tag}: this driver ok={driver.n_ok} failed={driver.n_failed} "
          f"interrupted={int(driver.stop)} wall={time.time() - t0:.0f}s; {n_marked} exposures marked failed", flush=True)
    print(f"TALLY whole list: {summarise_states(states)}", flush=True)
    if code == 0 and not args.restage_mismatched and any(v[0] == "mismatch" for v in states.values()):
        code = 3
    # Node-wide, so tmpfs files and children count; ru_maxrss is in KiB on Linux.
    largest = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2
    print(f"MEMORY {driver.tag}: available at start {start_available:.0f} GB, lowest {driver.min_available:.0f} GB, "
          f"peak use above start {start_available - driver.min_available:.0f} GB; largest single child RSS "
          f"{largest:.2f} GB", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())

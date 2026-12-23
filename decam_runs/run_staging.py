#!/usr/bin/env python
"""Per-node driver: run many `python -m campari.decam.staging` processes, one exposure each.

Work distribution: exposures whose shard exists are done. Every other exposure is taken with an atomically
created claim file (<log-dir>/claims/<expnum>.c<gen>) that the owning driver touches every minute, so any number
of drivers and jobs can share one output directory, and a claim abandoned by a dead node is taken over after
--stale-sec. --slice i/n gives a driver a primary share (rows i, i+n, ... of the list); with --steal it goes on
to other shares when its own is finished.

Exit code 0 unless the infrastructure fails (2): failed exposures are counted and reported, not fatal.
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
    """(run id, number of attempts) of a failure marker, or None."""
    try:
        run_id, attempts = path.read_text().split()[:2]
        return run_id, int(attempts)
    except (FileNotFoundError, ValueError):
        return None


class Driver:
    def __init__(self, args):
        self.args = args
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
        subprocess.run([sys.executable, "-s", "-c", f"import {MODULE}, decam_cosmology, h5py, pyarrow"],
                       check=True, cwd=self.tmp_root, timeout=600)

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
        """Claim the next exposure that is not done, not failed in this run and not held by another driver."""
        done = set(os.listdir(self.out_dir))
        seen = self.claims.scan()
        for expnum in order:
            if expnum in self.running or self.shard(expnum).name in done:
                continue
            failure = read_failure(self.log_dir / "failed" / str(expnum))
            if failure and (failure[0] == self.run_id or (failure[1] >= MAX_ATTEMPTS and not self.args.retry_failed)):
                continue
            if not self.claims.take(expnum, seen):
                continue
            if self.shard(expnum).exists():          # finished between the listing and the claim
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
            else:
                status = f"failed(rc={proc.returncode})"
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
        elif status != "interrupted":
            self.n_failed += 1
            previous = read_failure(marker)
            marker.write_text(f"{self.run_id} {previous[1] + 1 if previous else 1} {status}\n")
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

    if args.dry_run:
        out = pathlib.Path(args.out_dir)
        have = set(os.listdir(out)) if out.is_dir() else set()
        pending = [e for e in own if f"shard_{e}.h5" not in have]
        print(f"slice {args.slice}: {len(own)} exposures in share, {len(pending)} without a shard, "
              f"{args.workers} workers, steal={args.steal}")
        for e in own:
            print(f"  {e}{'  (shard exists)' if f'shard_{e}.h5' in have else ''}")
        return 0

    driver = Driver(args)
    try:
        driver.preflight()
    except Exception as exc:
        print(f"INFRASTRUCTURE FAILURE in preflight: {exc!r}", file=sys.stderr, flush=True)
        return 2
    print(f"{driver.tag}: {len(own)} exposures in slice {args.slice}, {args.workers} workers", flush=True)
    t0 = time.time()
    start_available = available_gb()
    code = driver.run(order)
    have = set(os.listdir(driver.out_dir))
    n_done = sum(f"shard_{e}.h5" in have for e in expnums)
    n_marked = sum((driver.log_dir / "failed" / str(e)).exists() for e in expnums)
    print(f"TALLY {driver.tag}: this driver ok={driver.n_ok} failed={driver.n_failed} "
          f"interrupted={int(driver.stop)} wall={time.time() - t0:.0f}s; whole list: {n_done}/{len(expnums)} shards, "
          f"{n_marked} exposures marked failed", flush=True)
    # Node-wide, so tmpfs files and children count; ru_maxrss is in KiB on Linux.
    largest = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2
    print(f"MEMORY {driver.tag}: available at start {start_available:.0f} GB, lowest {driver.min_available:.0f} GB, "
          f"peak use above start {start_available - driver.min_available:.0f} GB; largest single child RSS "
          f"{largest:.2f} GB", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())

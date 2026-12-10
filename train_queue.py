"""Run the trainings listed in train_queue.txt ONE AT A TIME (never two at once).

    .\.venv\Scripts\python.exe train_queue.py                      # in a terminal, or hidden:
    Start-Process .\.venv\Scripts\python.exe -ArgumentList 'train_queue.py' -WindowStyle Hidden

train_queue.txt has one job per line:   name | command
The command is run by cmd.exe from this folder, so ">> game\\log 2>> game\\log.err" keeps its output (avoid spaces in paths, or quote them).
Lines starting with # are ignored. The file is read again before every job, so you can add, remove or reorder the waiting
lines while the queue runs. A job that has ended is marked "# done" (exit code 0) or "# failed" in the file; start times,
end times and exit codes go to train_queue.log. Jobs run at BelowNormal priority so the PC stays usable.

To skip the job that is running now, stop it (taskkill /PID <pid> /T /F): the queue marks it "failed" and starts the next one.
To stop the whole queue, stop this script first, then the running job.
"""
import datetime
import os
import re
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
QUEUE = os.path.join(ROOT, "train_queue.txt")
LOG = os.path.join(ROOT, "train_queue.log")
BELOW_NORMAL, NO_WINDOW = 0x00004000, 0x08000000     # Windows process creation flags


def log(text):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {text}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_lines():
    with open(QUEUE, encoding="utf-8-sig") as f:       # tolerates the BOM some editors add
        return f.read().splitlines()


def next_job():
    """(raw line, name, command) of the first job that is not commented out, or None."""
    for line in read_lines():
        s = line.strip()
        if s and not s.startswith("#") and "|" in s:
            name, command = (part.strip() for part in s.split("|", 1))
            if re.fullmatch(r"[\w.-]+", name) and command:       # "name | command"; anything else is not a job
                return line, name, command
    return None


def mark(raw_line, status):
    lines = read_lines()
    if raw_line in lines:
        i = lines.index(raw_line)
        lines[i] = f"# {status} {datetime.datetime.now():%Y-%m-%d %H:%M} | {raw_line.strip().split('|', 1)[0].strip()} | {raw_line.strip().split('|', 1)[1].strip()}"
        tmp = QUEUE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, QUEUE)


def main():
    os.chdir(ROOT)
    log("queue started")
    while True:
        job = next_job()
        if job is None:
            log("queue is empty - finished")
            return
        raw, name, command = job
        log(f"START {name}: {command}")
        t0 = time.time()
        proc = subprocess.Popen(command, shell=True, cwd=ROOT, creationflags=BELOW_NORMAL | NO_WINDOW)
        code = proc.wait()
        log(f"END   {name}: exit code {code} after {(time.time() - t0) / 60:.1f} min")
        mark(raw, "done" if code == 0 else "failed")


if __name__ == "__main__":
    main()

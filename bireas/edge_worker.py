"""Run one Orin job in a separate process."""

from .device import worker_job

if __name__ == "__main__":
    import sys

    worker_job(sys.argv[1])

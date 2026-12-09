"""Stage the next Science input on this card's disk while its previous fit runs."""
import os
import select
import sys
import time
import worker as trainer


def run(domain, layer, predecessor):
    assert domain == "Science" and 1 <= layer <= 64
    original_inputs = trainer.Inputs
    try:
        prior = os.pidfd_open(predecessor) if predecessor else None
    except ProcessLookupError:
        prior = None

    def staged_inputs(*args):
        inputs = original_inputs(*args)
        if prior is not None:
            # A staged Science bank occupies ~28 GiB. Retain the verified disk copy
            # and give the running fit priority in the host page cache.
            with open(inputs.bank.filename, "rb") as bank:
                os.posix_fadvise(bank.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            poll = select.poll()
            poll.register(prior, select.POLLIN)
            deadline = trainer.m.rd(trainer.ROOT/"BUDGET.json")["deadline"] - 55
            while not poll.poll(1000):
                if time.time() >= deadline or (trainer.ROOT/"STOP").exists():
                    raise SystemExit(0)
        return inputs
    trainer.Inputs = staged_inputs
    try:
        trainer.fit(domain, layer)
    finally:
        if prior is not None:
            os.close(prior)


if __name__ == "__main__":
    run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))

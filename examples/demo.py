"""A small script to try inspectai on.

    inspectai watch 14 20 examples/demo.py
    python examples/demo.py
"""
import time


def setup():
    return list(range(1000))


def heavy(data):
    total = 0                                  # line 14
    for _ in range(3):                         # 15
        for x in range(2_000_000):             # 16
            total += x * x                     # 17
    blob = bytearray(200 * 1024 * 1024)        # 18  allocates 200 MB
    time.sleep(0.5)                            # 19
    return total + len(blob)                   # 20


if __name__ == "__main__":
    data = setup()
    print("before")
    time.sleep(0.3)
    print("result", heavy(data))
    time.sleep(0.3)
    print("after")

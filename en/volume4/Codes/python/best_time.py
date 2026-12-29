import time


def best_time(f, *args, repeat=5):
    """Smallest time, in seconds, of several calls of
    f(*args). The smallest is the one with the least
    interference from the other programs of the computer.
    """
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        f(*args)
        times.append(time.perf_counter() - t)
    return min(times)

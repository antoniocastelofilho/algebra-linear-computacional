import time


def mede(f, *args, vezes=5):
    """Menor tempo, em segundos, de várias chamadas de
    f(*args). O menor é o que tem menos interferência dos
    outros programas do computador.
    """
    tempos = []
    for _ in range(vezes):
        t = time.perf_counter()
        f(*args)
        tempos.append(time.perf_counter() - t)
    return min(tempos)

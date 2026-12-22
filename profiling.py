import time

def timed_call(stage_times: dict, stage: str, func, *args, **kwargs):

    start = time.perf_counter()

    try:
        return func(*args, **kwargs)

    finally:
        elapsed = time.perf_counter() - start

        stage_times[stage] = (
            stage_times.get(stage, 0.0) + elapsed
        )
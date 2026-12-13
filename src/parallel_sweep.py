"""Параллельные опыты PyBullet: отдельный процесс на рабочего (Windows spawn).

Вызывать из ноутбука через импорт. В обычном .py запуск пула должен находиться
под if __name__ == '__main__'. Запись файлов остаётся в вызывающем процессе.
"""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
import os

from .simulation import GraspSimulation


DEFAULT_MAX_WORKERS = min(4, max(1, (os.cpu_count() or 2) - 1))
_worker_simulation = None


def _initialize_worker(settings):
    global _worker_simulation
    _worker_simulation = GraspSimulation(**settings)


def _run_experiment(experiment):
    offset_mm, angle_deg, force_n = experiment
    try:
        return _worker_simulation.simulate(
            force=force_n, angle=angle_deg, offset_x=offset_mm / 1000,
            render=False, record_history=False, verbose=False,
        )
    except Exception as error:
        raise RuntimeError(f'Experiment failed: offset_mm={offset_mm}, '
                           f'angle_deg={angle_deg}, force_n={force_n}') from error


def iter_parallel_results(experiments, *, settings=None,
                          max_workers=DEFAULT_MAX_WORKERS, max_pending=None):
    """Выдавать результаты по готовности; порядок отличается от входного.

    experiments: тройки (смещение в мм, угол в градусах, усилие на губку в Н).
    Физика идентична GraspSimulation.simulate(render=False).
    Очередь ограничена max_pending (по умолчанию 2 * max_workers).
    При прерывании закройте генератор через contextlib.closing: ожидается только
    завершение уже выполняющихся опытов, не всего перебора.
    """
    if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
        raise ValueError('max_workers must be a positive integer')
    if max_pending is None:
        max_pending = 2 * max_workers
    if not isinstance(max_pending, int) or isinstance(max_pending, bool) or max_pending < 1:
        raise ValueError('max_pending must be a positive integer')
    settings = dict(settings or {})
    GraspSimulation(**settings)  # Проверка настроек до запуска дочерних процессов.
    source = iter(experiments)
    pool = ProcessPoolExecutor(
        max_workers=max_workers, mp_context=get_context('spawn'),
        initializer=_initialize_worker, initargs=(settings,))
    pending = set()
    exhausted = False
    try:
        while pending or not exhausted:
            while not exhausted and len(pending) < max_pending:
                try:
                    experiment = next(source)
                except StopIteration:
                    exhausted = True
                    break
                pending.add(pool.submit(_run_experiment, experiment))
            if not pending:
                break
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                yield future.result()
    finally:
        for future in pending:
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)

"""
Гибридный метод оптимизации: <НАЗВАНИЕ КОМБИНАЦИИ>, вариант № <N>.
Автор: <Фамилия И. О.>, группа <...>.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — list[(int, str)] — моменты переключения методов: (nfe, "название этапа")
    snapshots — list[(int, str, np.ndarray)] — положения популяции/роя: (nfe, подпись, точки (n, 2))

Правила:
  * никакой печати и рисования внутри optimize (это искажает время);
  * все случайные числа — только из rng = np.random.default_rng(seed);
  * не превышать max_nfe: на битве лишнее вычисление прерывает запуск (запуск — неуспешный);
  * параметры метода задаются значениями по умолчанию ниже и на защите не меняются.
"""
from __future__ import annotations

import numpy as np

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    pop_size=40,          # TODO: параметры вашего метода с обоснованием в отчёте
    local_share=0.2,      # доля бюджета на локальное уточнение
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots}


# ------------------------------------------------------------- компоненты гибрида
def global_stage(B: Budget, rng, budget, pop_size, **_):
    """TODO: замените на свой глобальный метод (ГА, SA, ACO_R, ABC, PSO, DE ...).
    Сейчас — заглушка: случайный поиск."""
    B.stage("глобальный поиск")
    pop = rng.uniform(B.lo, B.hi, size=(pop_size, 2))
    B.snap("старт", pop)
    stop = B.nfe + budget
    while B.nfe < stop:
        pop = rng.uniform(B.lo, B.hi, size=(pop_size, 2))
        for x in pop:
            if B.nfe >= stop:
                break
            B.eval(x)
    B.snap("конец глобального этапа", pop)


def local_stage(B: Budget, rng, budget, **_):
    """TODO: замените на свой метод уточнения (Нелдер–Мид, метод ломаных, покоординатный спуск ...).
    Сейчас — заглушка: случайный поиск в уменьшающейся окрестности лучшей точки."""
    B.stage("локальное уточнение")
    step = (B.hi - B.lo) * 0.05
    stop = B.nfe + budget
    while B.nfe < stop:
        x = B.best_x + rng.normal(0, step)
        if B.eval(x) > B.best_f:
            step *= 0.995


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    n_local = int(max_nfe * p["local_share"])
    global_stage(B, rng, max_nfe - n_local, **p)
    local_stage(B, rng, B.left, **p)
    return B.result()

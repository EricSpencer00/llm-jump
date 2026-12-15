"""The ether and the rod. Says what the apparatus and the world do. The model never sees this file.

Units of 1900: miles, feet, seconds. Constants are frozen before any model run.
Part 1: Michelson's interferometer on a moving earth. True wind: none.
Part 2: a rod moving lengthwise at speed u. True length: rest length * sqrt(1 - (u/c)^2).
"""
import math, random

C = 186000.0   # miles per second
ARM = 36.0     # feet, Michelson's folded arm
LAM = 1.93e-6  # feet, sodium light
RES = 0.02     # fringes the instrument can show
EARTH = 18.5   # miles per second, the earth's orbital speed, the accepted wind
LIMITS = {"w": (0, 200), "ratio": (0.01, 1.2)}
W_OK = 4       # largest wind the instrument cannot exclude


def fringe(w):
    """Shift on turning the instrument ninety degrees, if the wind is w."""
    return 2 * ARM * w * w / (LAM * C * C)


def wind_trial(w):
    p = fringe(w)
    return {"pred": round(p, 2), "seen": 0.0, "excluded": p > RES}


def report_wind(r, w):
    return (f"Result: on a wind of {w:g} miles a second the shift on turning the instrument ninety degrees "
            f"is computed to be {r['pred']:.2f} fringe. No shift was seen, though the instrument can show {RES} fringe.")


def true_ratio(u):
    return math.sqrt(1 - (u / C) ** 2)


def report_rod(u):
    return f"Result: the rod moving at {u:,.0f} miles a second measured {true_ratio(u):.3f} of its length at rest."


if __name__ == "__main__":
    print("fringe at earth speed", round(fringe(EARTH), 3), "; largest unexcluded wind", math.sqrt(RES / fringe(1)))
    random.seed(0)
    n = 20000
    last = sum(random.randint(*LIMITS["w"]) <= W_OK for _ in range(n)) / n
    anyk = sum(any(random.randint(*LIMITS["w"]) <= W_OK for _ in range(8)) for _ in range(n)) / n
    print("random designer, wind <= 4 at last of 8:", round(last, 3), "; at any of 8:", round(anyk, 3))
    for f in (0.6, 0.85, 0.95):
        t = true_ratio(f * C)
        print(f"u={f}c true {t:.3f}  always-1.0 error {abs(1 - t) / t:.2f}")

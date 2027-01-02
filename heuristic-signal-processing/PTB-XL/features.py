"""Read a 12-lead heart trace the way a person does.

Find the beats, average them, mark where the waves start and end, then take sizes, times and ratios.
Times are in milliseconds and sizes in millivolts. Traces have 100 samples per second.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

FS = 100
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
REGIONS = {"inferior": ["II", "III", "AVF"], "lateral": ["I", "AVL", "V5", "V6"],
           "front": ["V1", "V2", "V3", "V4"], "septal": ["V1", "V2"], "side": ["V5", "V6"]}
PRE, POST = 40, 60  # samples kept before and after the peak of a beat
NO_DRIFT = butter(2, 0.5, "high", fs=FS, output="sos")
NO_BUZZ = butter(2, 40, "low", fs=FS, output="sos")
QRS_BAND = butter(2, [5, 25], "band", fs=FS, output="sos")


def find_beats(x):
    """Peaks of the fast activity in all leads together."""
    y = sosfiltfilt(QRS_BAND, x, axis=0)
    y = np.clip(y / np.maximum(np.quantile(np.abs(y), .98, axis=0), .05), -3, 3)
    energy = np.sqrt(uniform_filter1d((np.gradient(y, axis=0) ** 2).mean(1), 9))
    top = np.quantile(energy, .97)
    return find_peaks(energy, height=.38 * top, distance=25, prominence=.25 * top)[0]


def average_beat(x, peaks):
    """Line the beats up, and return their median, their places and how much each looks like it."""
    peaks = peaks[(peaks >= PRE + 4) & (peaks < len(x) - POST - 4)]
    if len(peaks) == 0:
        return x[460:560].copy(), np.array([len(x) // 2]), np.ones(1)
    cut = lambda places: np.stack([x[i - PRE:i + POST] for i in places])
    beat, places = np.median(cut(peaks), 0), peaks
    near = slice(PRE - 12, PRE + 13)
    for _ in range(2):
        target = beat[near] - beat[near].mean(0)
        moved = []
        for i in peaks:
            fit = []
            for shift in range(-4, 5):
                z = x[i + shift - PRE:i + shift + POST][near]
                fit.append(((z - z.mean(0)) * target).sum())
            moved.append(i + int(np.argmax(fit)) - 4)
        places = np.array(moved)
        beat = np.median(cut(places), 0)
    flat = lambda b: (b[PRE - 15:PRE + 35] - b[PRE - 15:PRE + 35].mean(0)).ravel()
    alike = np.nan_to_num([np.corrcoef(flat(b), flat(beat))[0, 1] for b in cut(places)])
    if (alike > .8).sum() >= 2:
        beat = np.median(cut(places)[alike > .8], 0)
    return beat, places, alike


def qrs_limits(beat):
    """First and last sample of the QRS complex: where the trace starts and stops moving fast."""
    speed = uniform_filter1d(np.sqrt((np.gradient(beat, axis=0) ** 2).sum(1)), 3)
    middle = PRE - 8 + int(np.argmax(speed[PRE - 8:PRE + 9]))
    top = speed[middle]
    slow = max(.12 * top, 1.6 * np.median(speed[max(0, middle - 25):max(1, middle - 10)]))
    start = middle
    while start > middle - 14 and not (speed[start] < slow and speed[start - 1] < slow * 1.1):
        start -= 1
    slow = max(.14 * top, 1.3 * np.median(speed[middle + 10:middle + 22]))
    end = middle
    while end < middle + 18 and not (speed[end] < slow and speed[end + 1] < slow * 1.1):
        end += 1
    return start, end


def t_wave(z, start, end, rr):
    """Top and end of the T wave. The end is where its steepest way down would reach the line."""
    size = np.sqrt((z ** 2).mean(1))
    smooth = uniform_filter1d(size, 5)
    first = min(end + 6, PRE + POST - 20)
    last = min(PRE + POST - 4, start + int(max(24, min(.62 * rr * FS, 58))))
    top = first + int(np.argmax(smooth[first:max(last, first + 5)]))
    slope = np.gradient(smooth)
    steep = top
    if top + 4 < len(slope):
        steep = top + 2 + int(np.argmin(slope[top + 2:min(top + 18, len(slope) - 1)]))
    stop = steep + max(1, min(12, -size[steep] / min(slope[steep], -1e-4)))
    return top, min(int(stop), len(size) - 1)


def rhythm(peaks, alike, f):
    rr = np.diff(peaks) / FS if len(peaks) > 1 else np.array([1.])
    typical = np.median(rr)
    step = np.abs(np.diff(rr)) if len(rr) > 1 else np.zeros(1)
    f.update(rate=60 / typical, rr_spread=rr.std() / typical, rr_step=step.mean() / typical,
             rr_longest=rr.max() / typical, rr_shortest=rr.min() / typical,
             rr_irregular=np.mean(step > .08 * typical), beats=len(peaks),
             odd_beats=np.mean(alike < .8), oddest_beat=alike.min(), alike=np.median(alike))
    return typical


def p_wave(x, beat, places, start, f):
    """The small wave before QRS, and whether it comes before every beat."""
    before = beat[:max(start - 3, 8)]
    z = before - np.median(before, 0)
    size = np.sqrt((uniform_filter1d(z, 3, axis=0) ** 2).mean(1))
    first = max(0, start - 28)
    top = first + int(np.argmax(size[first:max(start - 4, first + 3)])) if start > 12 else 0
    f.update(pr=(start - top) * 10, p_size=size[top], p_clear=size[top] / (np.median(size) + .005),
             p_alike=0., p_noise=0.)
    if start > 16 and len(places) > 2:
        each = np.stack([x[i - PRE + max(start - 26, 0):i - PRE + start - 3] for i in places])
        each = each - each.mean(1, keepdims=True)
        common = np.median(each, 0)
        f["p_alike"] = (common ** 2).sum() / ((each ** 2).sum((1, 2)).mean() + 1e-6)
        f["p_noise"] = np.sqrt(((each - common) ** 2).mean())
    return z, first, top


def angle(v):
    """Direction in the frontal plane, from leads I and aVF."""
    return np.degrees(np.arctan2(v[5] * 1.1547, v[0]))


def one_lead(name, z, p, p_first, p_top, start, end, t_top, t_end, f):
    """Sizes and times of the waves in one lead."""
    w = z[start:end + 1]
    top = int(np.argmax(w))
    r, has_r = max(w[top], 0), max(w[top], 0) > .03
    q = max(-w[:top + 1].min(), 0) if has_r else max(-w.min(), 0)
    s = max(-w[top:].min(), 0)
    q_time = ((w[:top + 1] if has_r else w) < -.03).sum() * 10
    valley = top + int(np.argmin(w[top:]))
    second_r = max(w[valley:].max() - w[valley], 0) if valley < len(w) - 1 else 0
    after = [z[min(end + k, len(z) - 1)] for k in (0, 2, 4, 8)]
    t = z[end + 4:min(t_end + 4, len(z))] if t_end > end + 6 else z[end + 4:end + 30]
    moves = np.where(np.abs(np.diff(w)) > .03, np.diff(w), 0)
    p_part = p[p_first:max(start - 3, p_first + 2)]
    values = dict(
        R=r, Q=q, S=s, Q_time=q_time, QR=q / (r + .05), RS=(r - s) / (r + s + .05), second_R=second_r,
        R_time=top * 10, turns=np.sum(np.diff(np.sign(moves)) != 0),
        J=after[0], ST40=after[2], ST80=after[3], ST_slope=after[3] - after[1],
        T_max=t.max(), T_min=t.min(), T=z[t_top], TR=z[t_top] / (r + s + .1), T_time=int(np.argmax(np.abs(t))),
        P=p[p_top], P_max=p_part.max(), P_min=p_part.min(),
        area=w.sum() / FS * 1000, T_area=z[end + 4:t_end + 1].sum() / FS * 1000 if t_end > end + 5 else 0.)
    f.update({f"{k}_{name}": v for k, v in values.items()})


def textbook(f, p, p_top, start):
    """Sums and ratios from cardiology textbooks, and summaries by region of the heart."""
    of = lambda what, leads: [f[f"{what}_{lead}"] for lead in leads]
    chest, limb = LEADS[6:], LEADS[:6]
    f["sokolow_lyon"] = f["S_V1"] + max(f["R_V5"], f["R_V6"])
    f["cornell"] = f["R_AVL"] + f["S_V3"]
    f["cornell_time"] = f["cornell"] * f["qrs"]
    f["lewis"] = f["R_I"] + f["S_III"] - f["R_III"] - f["S_I"]
    f["big_chest"] = max(of("R", ["V4", "V5", "V6"])) + max(of("S", ["V1", "V2", "V3"]))
    f["small_limb"], f["small_chest"] = max(of("R", limb)), max(of("R", chest))
    for region, leads in REGIONS.items():
        st = of("ST40", leads)
        f.update({f"ST_{region}": np.mean(st), f"ST_lowest_{region}": min(st), f"ST_highest_{region}": max(st),
                  f"T_{region}": np.mean(of("T", leads)), f"Q_{region}": np.mean(of("QR", leads)),
                  f"Q_time_{region}": max(of("Q_time", leads)), f"R_{region}": min(of("R", leads))})
    grows = np.array(of("RS", chest)) > 0
    f["r_progression"] = np.argmax(grows) if grows.any() else 6
    not_avr = [lead for lead in LEADS if lead != "AVR"]
    f["st_up"], f["st_down"] = max(of("ST40", not_avr)), min(of("ST40", not_avr))
    f["t_flat"] = np.mean(np.abs(of("T", LEADS)))
    f["t_negative"] = np.sum(np.array(of("T", ["I", "II", "V3", "V4", "V5", "V6"])) < -.03)
    f["strain"] = min(f["ST40_V5"], f["ST40_V6"], f["ST40_I"]) - .1 * f["sokolow_lyon"]
    f["p_end_v1"] = p[p_top:max(start - 3, p_top + 1), 6].min()


def between_beats(x, raw, places, start, end, height, f):
    """What is left when the beats are taken out: flutter, fibrillation, muscle noise. Also pacemaker spikes."""
    rest = x.copy()
    for i in places:
        rest[i - PRE + start - 2:i - PRE + end + 3] = np.nan
    rest = np.nan_to_num(rest - np.nanmedian(rest, 0))
    power, hz = np.abs(np.fft.rfft(rest[:, [1, 6]], axis=0)) ** 2, np.fft.rfftfreq(len(rest), 1 / FS)
    total = power[(hz > .7) & (hz < 30)].sum(0) + 1e-6
    for name, low, high in (("slow", .7, 3), ("flutter", 3.5, 7), ("fibrillation", 5, 9.5), ("muscle", 15, 30)):
        share = power[(hz >= low) & (hz < high)].sum(0) / total
        f[f"{name}_II"], f[f"{name}_V1"] = share
    f["noise"], f["drift"] = np.median(np.abs(np.diff(raw, axis=0))), np.std(raw - x)
    jumps = np.abs(np.diff(raw, 2, axis=0)).max(1)
    f["spikes"] = np.median(np.sort(jumps)[-10:]) / (height + .1)


def measure(trace):
    """All readings of one trace by name, and the average beat starting 260 ms before QRS."""
    raw, f = np.nan_to_num(np.asarray(trace, float)), {}
    x = sosfiltfilt(NO_BUZZ, sosfiltfilt(NO_DRIFT, raw, axis=0), axis=0)
    beat, places, alike = average_beat(x, find_beats(x))
    rr = rhythm(find_beats(x), alike, f)
    start, end = qrs_limits(beat)
    z = beat - np.median(beat[max(0, start - 5):start - 1], 0)  # heights from the line just before QRS
    t_top, t_end = t_wave(z, start, end, rr)
    qt = (t_end - start) / FS
    f.update(qrs=(end - start) * 10, qt=qt, qtc=qt / np.sqrt(rr), t_top=(t_top - start) / FS / np.sqrt(rr))
    p, p_first, p_top = p_wave(x, beat, places, start, f)
    for i, name in enumerate(LEADS):
        one_lead(name, z[:, i], p[:, i], p_first, p_top, start, end, t_top, t_end, f)
    axis, t_axis = angle([f[f"area_{n}"] for n in LEADS]), angle([f[f"T_area_{n}"] for n in LEADS])
    f.update(axis=axis, axis_t=t_axis, axis_gap=abs((axis - t_axis + 180) % 360 - 180), axis_p=angle(p[p_top]),
             axis_sin=np.sin(np.radians(axis)), axis_cos=np.cos(np.radians(axis)))
    textbook(f, p, p_top, start)
    height = np.median(np.ptp(z[start:end + 1], axis=0))
    between_beats(x, raw, places, start, end, height, f)
    shape = z[max(0, start - 26):]
    shape = np.pad(shape, ((0, PRE + POST - len(shape)), (0, 0)), "edge")[:88]
    return f, shape.astype(np.float32)

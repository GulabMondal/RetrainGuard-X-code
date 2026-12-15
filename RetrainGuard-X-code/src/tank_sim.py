"""Emulated water-tank testbed (simulation only; no hardware).
Process: tank level h [cm], pump inflow controlled by a PLC with hysteresis set-points,
outflow through an operator-set valve (q_out = k_v * v * sqrt(h)). Sensors at 1 Hz:
ultrasonic level (observed), inflow and outflow meters, pump and valve states, set-points,
and an independent pressure-type reference level (trusted channel Z, separate noise/bias).
Genuine drift: slow changes of demand profile (valve schedule), set-point changes, and
flow-meter gain ageing. Attack episodes: level-sensor offset, pump override, flow-sensor
bias, valve override; recorded only to build labelled evaluation episodes."""
import numpy as np

AREA, KV, QP = 1500.0, 9.0, 120.0      # cm^2, valve coefficient, pump flow [cm^3/s]

def simulate(hours, rng, regime=0.0, attacks=0, start_t=0):
    n = int(hours * 3600); h = 50.0; pump = 0; out = np.zeros((n, 12), np.float32); lab = np.zeros(n, np.int8)
    lo, hi = 40.0 + 5 * regime, 70.0 + 5 * regime
    gain_drift = 1.0 + 0.04 * regime
    v = 0.5; att = []
    if attacks:
        gap = n // (attacks + 1)
        for i in range(attacks):
            s = gap * (i + 1) + rng.integers(-gap // 4, gap // 4); d = int(rng.integers(90, 600))
            att.append((s, s + d, int(rng.integers(4)), rng.uniform(0.6, 1.4)))
    for t in range(n):
        tt = start_t + t
        if tt % 1800 == 0: v = np.clip(0.45 + 0.25 * np.sin(2 * np.pi * tt / 86400 * (1 + 0.3 * regime)) + rng.normal(0, 0.05), 0.15, 0.95)
        a = next((x for x in att if x[0] <= t < x[1]), None)
        kind = a[2] if a else -1; mag = a[3] if a else 0
        h_meas_true = h + rng.normal(0, 0.15)
        h_seen = h_meas_true + (18 * mag if kind == 0 else 0)
        if h_seen < lo: pump = 1
        elif h_seen > hi: pump = 0
        pmp = 1 if kind == 1 else pump
        q_in = QP * pmp; vv = min(0.98, v + 0.5 * mag) if kind == 3 else v
        q_out = KV * vv * np.sqrt(max(h, 0.0))
        h = max(0.0, h + (q_in - q_out) / AREA)
        qin_m = q_in * gain_drift + rng.normal(0, 1.0) + (45 * mag if kind == 2 else 0)
        qout_m = q_out + rng.normal(0, 1.0)
        z = 0.98 * h + 1.0 + rng.normal(0, 0.25)       # trusted reference level (independent sensor)
        out[t] = [h_seen, qin_m, qout_m, pmp, vv, lo, hi, z, h_seen - z, qin_m - qout_m, pump, v]
        lab[t] = 1 if a else 0
    R = 10; m = n // R * R
    return out[:m].reshape(-1, R, 12).mean(1), lab[:m].reshape(-1, R).max(1)

def build(seed=0):
    rng = np.random.default_rng(seed)
    anchor, _ = simulate(60, rng, 0.0)
    upd = np.concatenate([simulate(24.5, rng, 0.25 * i, start_t=int(i * 24.5 * 3600))[0] for i in range(8)])
    real = [simulate(30, rng, 0.0, attacks=12), simulate(30, rng, 0.3, attacks=13)]
    final = [simulate(30, rng, 0.6, attacks=12), simulate(30, rng, 1.0, attacks=13)]
    cols = np.array(['LIT_obs', 'FIT_in', 'FIT_out', 'PUMP', 'VALVE', 'SP_lo', 'SP_hi', 'LIT_ref', 'LIT_diff', 'NET_FLOW', 'PUMP_cmd', 'VALVE_cmd'])
    np.savez_compressed('results/tank_10s.npz', cols=cols, anchor=anchor, upd=upd,
                        real1_X=real[0][0], real1_y=real[0][1], real2_X=real[1][0], real2_y=real[1][1],
                        fin1_X=final[0][0], fin1_y=final[0][1], fin2_X=final[1][0], fin2_y=final[1][1])

if __name__ == '__main__':
    build(); print('ok')

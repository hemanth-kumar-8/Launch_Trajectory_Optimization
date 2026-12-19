# qaic_uc099_12params_qpu.py
# APSCHE UC-099: 12 qubits = 12 launch parameters, QAOA optimiser for 3 missions.
# One parameterised circuit, transpiled ONCE, bound per mission, sent to the IBM QPU as ONE job.
#
# Run locally (no token needed):   python qaic_uc099_12params_qpu.py
# Run on a real QPU (PowerShell):  $env:IBM_QUANTUM_TOKEN="..." ; $env:IBM_INSTANCE_CRN="crn:v1:..."
#                                  python qaic_uc099_12params_qpu.py

import os
import itertools
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.primitives import StatevectorSampler, StatevectorEstimator
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo

# ==============================================================================
# 1. CONFIGURATION (credentials come from environment variables, never from the file)
# ==============================================================================
IBM_QUANTUM_TOKEN = os.getenv("IBM_QUANTUM_TOKEN")   # None -> local simulator only
IBM_INSTANCE_CRN = os.getenv("IBM_INSTANCE_CRN")
IBM_BACKEND_NAME = None                              # None = least busy 12+ qubit QPU

MISSION_IDS = ["M01", "M02", "M03"]                  # all three run in ONE batch / ONE QPU job
SHOTS = 2048
QPU_REPS, SIM_REPS = 1, 2                            # QAOA layers: p=1 on hardware keeps the circuit shallow
QPU_MAX_TWO_QUBIT_GATES = 80                         # safety gate: refuse to submit a deeper circuit
QPU_MAX_SECONDS = 300                                # safety cap on QPU time billed for the job
ENERGY_SCALE = 40.0                                  # scales relative changes into a good QAOA energy range
MASS_MARGIN = 0.92                                   # never load the rocket above 92% of its capacity
RIDESHARE_KG = 1200.0                                # mass added when q06 (rideshare) is switched on
CAPACITY_PENALTY = 5.0

# ==============================================================================
# 2. ROCKETS, MISSIONS AND THE 12 PARAMETERS
# ==============================================================================
ROCKET_SPECS = {
    "Falcon 9": {"liftoff_mass_kg": 549000, "dry_mass_kg": 25600, "isp_sec": 311.0, "base_cost_musd": 69.75, "reusable": True},
    "LVM3":     {"liftoff_mass_kg": 640000, "dry_mass_kg": 52000, "isp_sec": 335.0, "base_cost_musd": 60.00, "reusable": False},
    "PSLV-XL":  {"liftoff_mass_kg": 320000, "dry_mass_kg": 30000, "isp_sec": 285.0, "base_cost_musd": 25.00, "reusable": False},
}

# wind_ms and temp_c are illustrative placeholders: replace them with the real launch-day forecast.
MISSIONS_DB = {
    "M01": {"name": "Chandrayaan-3", "rocket": "LVM3", "orbit": "HEO", "altitude_km": 36500, "payload_kg": 3900,
            "weather": "Clear", "risk": "Low", "wind_ms": 6.0, "temp_c": 30.0,
            "weights": {"time": 0.35, "fuel": 0.45, "cost": 0.20}},
    "M02": {"name": "Starlink-Group6", "rocket": "Falcon 9", "orbit": "LEO", "altitude_km": 550, "payload_kg": 17400,
            "weather": "Clear", "risk": "Low", "wind_ms": 8.0, "temp_c": 27.0,
            "weights": {"time": 0.20, "fuel": 0.45, "cost": 0.35}},
    "M03": {"name": "Aditya-L1", "rocket": "PSLV-XL", "orbit": "HEO", "altitude_km": 19500, "payload_kg": 1480,
            "weather": "Cloudy", "risk": "Medium", "wind_ms": 9.0, "temp_c": 28.0,
            "weights": {"time": 0.30, "fuel": 0.40, "cost": 0.30}},
}
CUSTOM_MISSION = None   # optional 4th mission dict (needs the same keys as above, incl. wind_ms and temp_c)

WEATHER_PENALTY = {"Clear": 1.00, "Cloudy": 1.05, "Windy": 1.15, "Storm": 1.40}
RISK_PENALTY = {"Low": 1.00, "Medium": 1.10, "High": 1.25, "Critical": 1.50}

# Qubit order q00..q11 (1 = optimisation lever ON, 0 = standard flight)
PARAMETERS = [
    ("q00", "Launch Window",          "Optimal azimuth window shift"),
    ("q01", "Launch Angle",           "Early gravity-turn pitch kick"),
    ("q02", "Thrust",                 "Max-Q aerodynamic throttle-down"),
    ("q03", "Specific Impulse",       "Propellant sub-cooling / Isp boost"),
    ("q04", "Fuel Mass",              "Propellant reserve & upper-stage coast"),
    ("q05", "Rocket Mass",            "Early fairing / stage mass jettison"),
    ("q06", "Payload Mass",           "Secondary CubeSat rideshare allocation"),
    ("q07", "Target Altitude",        "Hohmann orbit insertion profile"),
    ("q08", "Delta-V",                "Orbital-rotation velocity assist"),
    ("q09", "Wind Speed",             "Active wind-shear guidance compensation"),
    ("q10", "Temperature",            "Atmospheric density & boil-off trim"),
    ("q11", "Launch Cost & Risk",     "Cost-risk trade-off guard"),
]

# Hardware-friendly coupling graph: a simple chain q00-q01-...-q11 (11 links).
# A chain fits inside IBM's heavy-hex layout, so the transpiler needs no SWAP gates.
# Even links first, then odd links, so each group runs in parallel (shallow circuit).
CHAIN = [(i, i + 1) for i in range(11)]
PAIRS = CHAIN[0::2] + CHAIN[1::2]

# ==============================================================================
# 3. PHYSICS MODEL -> QUBO
#    Every lever has an effect on time (s), fuel (kg), cost ($M). Neighbouring levers interact.
#    The QUBO energy is the weighted, normalised sum of those SAME effects, so the
#    optimiser and the reported Time/Fuel/Cost can never disagree.
# ==============================================================================
def baseline_values(rocket, mission):
    weather = WEATHER_PENALTY.get(mission["weather"], 1.0)
    risk = RISK_PENALTY.get(mission["risk"], 1.0)
    T0 = 520.0 * (1.0 + mission["altitude_km"] / 45000.0) * weather
    F0 = (rocket["liftoff_mass_kg"] - rocket["dry_mass_kg"]) * 0.90 * weather
    C0 = rocket["base_cost_musd"] * risk
    return T0, F0, C0, risk

def lever_effects(rocket, mission):
    """Returns (single, pair): effects (dt, df, dc) of each lever and of each neighbouring pair."""
    T0, F0, C0, risk = baseline_values(rocket, mission)
    wind = mission["wind_ms"] / 10.0
    temp = min(max(mission["temp_c"] - 15.0, 0.0) / 20.0, 1.5)
    alt = min(mission["altitude_km"] / 36500.0, 1.0)
    reuse = 1.0 if rocket["reusable"] else 0.0
    isp_adj = 335.0 / rocket["isp_sec"]
    sur = (risk - 1.0) / risk          # share of baseline cost that is a risk surcharge
    single = [
        (-0.020 * T0, -0.008 * F0, 0.004 * C0),                                        # q00 launch window
        (-0.015 * T0, -0.010 * F0, (0.002 + 0.004 * wind) * C0),                       # q01 launch angle
        (+0.012 * T0, +0.004 * F0, (0.003 - 0.25 * sur) * C0),                         # q02 Max-Q throttle-down
        (-0.004 * T0, -0.018 * isp_adj * (1 + 0.5 * temp) * F0, 0.010 * C0),           # q03 Isp / sub-cooling
        (+0.020 * T0, (0.010 - 0.030 * alt) * F0, 0.003 * C0),                         # q04 reserve & coast
        (-0.006 * T0, -0.012 * F0, (0.004 + 0.012 * reuse) * C0),                      # q05 mass jettison
        (+0.002 * T0, +0.004 * F0, -0.045 * C0),                                       # q06 rideshare revenue
        ((0.010 + 0.045 * alt) * T0, -(0.004 + 0.030 * alt) * F0, 0.002 * C0),         # q07 Hohmann insertion
        (-0.008 * T0, -0.014 * (1 + 0.5 * alt) * F0, 0.004 * C0),                      # q08 rotation assist
        (-0.006 * wind * T0, -0.010 * wind * F0, (0.006 - 0.25 * sur * wind) * C0),    # q09 wind-shear guidance
        (+0.003 * T0, -(0.002 + 0.012 * temp) * F0, 0.003 * C0),                       # q10 boil-off trim
        (+0.004 * T0, 0.0, (-0.5 * sur + 0.008) * C0),                                 # q11 cost-risk guard
    ]
    pair = {
        (0, 1):   (-0.004 * T0, -0.003 * F0, 0.0),             # window + early pitch: synergy
        (1, 2):   (+0.004 * T0, +0.004 * F0, 0.0),             # pitch kick vs throttle-down: conflict
        (2, 3):   (-0.003 * T0, -0.002 * F0, 0.0),             # dense sub-cooled propellant sustains thrust
        (3, 4):   (0.0, -0.003 * F0, 0.0),                     # higher Isp needs less reserve
        (4, 5):   (0.0, +0.003 * F0, 0.0),                     # reserve mass vs early jettison
        (5, 6):   (+0.003 * T0, 0.0, +0.006 * C0),             # jettison + rideshare adapter work
        (6, 7):   (0.0, +0.005 * F0, 0.0),                     # heavier stack lengthens insertion burn
        (7, 8):   (0.0, -0.006 * F0, 0.0),                     # Hohmann + rotation assist: synergy
        (8, 9):   (+0.003 * wind * T0, +0.003 * wind * F0, 0.0),  # assist azimuth vs wind guidance
        (9, 10):  (0.0, +0.003 * F0, 0.0),                     # both draw trim propellant
        (10, 11): (0.0, 0.0, -0.002 * C0),                     # trim + guard: small synergy
    }
    return single, pair

def capacity_ok(rocket, mission, bits):
    cap = rocket["liftoff_mass_kg"] * 0.036
    return mission["payload_kg"] + RIDESHARE_KG * bits[6] <= MASS_MARGIN * cap

def evaluate_plan(rocket, mission, bits):
    """Physical Time (s), Fuel (kg), Cost ($M) of a 12-bit plan."""
    T0, F0, C0, _ = baseline_values(rocket, mission)
    single, pair = lever_effects(rocket, mission)
    t, f, c = T0, F0, C0
    for i, b in enumerate(bits):
        if b:
            t, f, c = t + single[i][0], f + single[i][1], c + single[i][2]
    for (i, j), (dt, df, dc) in pair.items():
        if bits[i] and bits[j]:
            t, f, c = t + dt, f + df, c + dc
    return {"time_s": t, "fuel_kg": f, "cost_musd": c, "active_count": int(sum(bits)),
            "capacity_ok": capacity_ok(rocket, mission, bits),
            "load_pct": 100.0 * (mission["payload_kg"] + RIDESHARE_KG * bits[6]) / (rocket["liftoff_mass_kg"] * 0.036)}

def build_qubo(rocket, mission):
    """12-variable QUBO and its Ising Hamiltonian for one mission."""
    w = mission["weights"]
    T0, F0, C0, _ = baseline_values(rocket, mission)
    single, pair = lever_effects(rocket, mission)
    score = lambda e: ENERGY_SCALE * (w["time"] * e[0] / T0 + w["fuel"] * e[1] / F0 + w["cost"] * e[2] / C0)

    qp = QuadraticProgram(name=f"UC099_{mission['name']}")
    for i in range(12):
        qp.binary_var(name=f"x_{i}")
    linear = {f"x_{i}": score(single[i]) for i in range(12)}
    if not capacity_ok(rocket, mission, [0] * 6 + [1] + [0] * 5):
        linear["x_6"] += CAPACITY_PENALTY       # rideshare would break the safe loading limit
    quadratic = {(f"x_{i}", f"x_{j}"): score(e) for (i, j), e in pair.items()}
    qp.minimize(linear=linear, quadratic=quadratic)
    qubo = QuadraticProgramToQubo().convert(qp)
    ising_op, _ = qubo.to_ising()
    return qubo, ising_op

# ==============================================================================
# 4. CLASSICAL BENCHMARK + ONE-CIRCUIT QAOA ENGINE
# ==============================================================================
def solve_classical_exact(qubo):
    """Brute force over all 4,096 plans (benchmark only)."""
    best_bits, best_val = None, float("inf")
    for bits in itertools.product([0, 1], repeat=12):
        val = qubo.objective.evaluate(list(bits))
        if val < best_val:
            best_val, best_bits = val, list(bits)
    return best_bits, best_val

def ising_coefficients(ising_op):
    h, J = {}, {}
    for label, coeff in ising_op.to_list():
        q = tuple(i for i, ch in enumerate(reversed(label)) if ch == "Z")
        if len(q) == 1:
            h[q[0]] = coeff.real
        elif len(q) == 2:
            J[q] = coeff.real
    return h, J

def build_parameterised_circuit(reps):
    """ONE symbolic circuit for every mission: h, J, gamma and beta are all free parameters."""
    h = ParameterVector("h", 12)
    J = ParameterVector("J", len(PAIRS))
    gamma, beta = ParameterVector("g", reps), ParameterVector("b", reps)
    qc = QuantumCircuit(12)
    qc.h(range(12))
    for layer in range(reps):
        cost = QuantumCircuit(12, name="cost")
        for i in range(12):
            cost.rz(2 * gamma[layer] * h[i], i)
        for k, (i, j) in enumerate(PAIRS):
            cost.rzz(2 * gamma[layer] * J[k], i, j)
        mixer = QuantumCircuit(12, name="mixer")
        mixer.rx(2 * beta[layer], range(12))
        qc.append(cost.to_gate(label=f"Cost(g{layer + 1}; h, J)"), range(12))
        qc.append(mixer.to_gate(label=f"Mixer(b{layer + 1})"), range(12))
    qc.measure_all()
    return qc, {"h": h, "J": J, "gamma": gamma, "beta": beta}

def mission_values(params, ising_op):
    h, J = ising_coefficients(ising_op)
    extra = set(J) - set(PAIRS)
    assert not extra, f"Ising couplings outside the hardware chain: {extra}"
    values = {params["h"][i]: h.get(i, 0.0) for i in range(12)}
    values.update({params["J"][k]: J.get(pair, 0.0) for k, pair in enumerate(PAIRS)})
    return values

def tune_angles(template, params, values, ising_op, starts=4):
    """Finds (beta, gamma) on the noiseless local simulator, so no QPU time is spent on tuning."""
    circuit = template.remove_final_measurements(inplace=False).decompose().assign_parameters(values)
    order = list(params["beta"]) + list(params["gamma"])
    estimator = StatevectorEstimator()

    def energy(x):
        bound = circuit.assign_parameters(dict(zip(order, x)))
        return float(estimator.run([(bound, ising_op)]).result()[0].data.evs)

    rng = np.random.default_rng(42)
    best = None
    for _ in range(starts):
        res = minimize(energy, rng.uniform(0, np.pi, len(order)), method="COBYLA", options={"maxiter": 60})
        if best is None or res.fun < best.fun:
            best = res
    return dict(zip(order, best.x))

def connect_qpu():
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=IBM_QUANTUM_TOKEN, instance=IBM_INSTANCE_CRN)
    if IBM_BACKEND_NAME:
        return service.backend(IBM_BACKEND_NAME)
    return service.least_busy(operational=True, simulator=False, min_num_qubits=12)

def two_qubit_gates(circuit):
    return sum(n for g, n in circuit.count_ops().items() if g in ("cx", "cz", "ecr", "rzz"))

def run_qaoa_batch(ising_ops, shots=SHOTS):
    """Build once, transpile ONCE, bind per mission, run all missions in a single job."""
    backend, backend_used = None, "Local StatevectorSampler"
    if IBM_QUANTUM_TOKEN:
        try:
            backend = connect_qpu()
            backend_used = backend.name
        except Exception as exc:
            print(f"[Safety] QPU unavailable ({exc}); using the local simulator instead.")
            backend_used = "Local StatevectorSampler (QPU unavailable)"
    reps = QPU_REPS if backend else SIM_REPS
    template, params = build_parameterised_circuit(reps)

    # ---- THE ONLY TRANSPILATION ----
    target = {"backend": backend} if backend else {"basis_gates": ["rz", "sx", "x", "cx"]}
    isa = generate_preset_pass_manager(optimization_level=3, **target).run(template)
    n2q = two_qubit_gates(isa)
    print(f"[Transpile] 1 parameterised circuit transpiled once: depth {isa.depth()}, "
          f"{n2q} two-qubit gates, {len(template.parameters)} parameters")

    # ---- Safety gate before spending any QPU time ----
    if backend and n2q > QPU_MAX_TWO_QUBIT_GATES:
        print(f"[Safety] {n2q} two-qubit gates exceed the limit of {QPU_MAX_TWO_QUBIT_GATES}; running locally instead.")
        backend, backend_used = None, "Local StatevectorSampler (QPU safety limit)"

    bound, tuned = [], []
    for op in ising_ops:
        values = mission_values(params, op)
        angles = tune_angles(template, params, values, op)
        tuned.append({**values, **angles})
        if backend:
            bound.append(isa.assign_parameters(tuned[-1]))        # bind only, no re-transpile

    job_id = "LOCAL-SIM"
    result = None
    if backend:
        try:
            from qiskit_ibm_runtime import SamplerV2
            sampler = SamplerV2(mode=backend)
            try:  # error suppression; skipped quietly if this runtime version lacks an option
                sampler.options.dynamical_decoupling.enable = True
                sampler.options.dynamical_decoupling.sequence_type = "XpXm"
                sampler.options.twirling.enable_gates = True
                sampler.options.twirling.enable_measure = True
                sampler.options.max_execution_time = QPU_MAX_SECONDS
            except Exception as exc:
                print(f"[Notice] Some error-suppression options were not applied ({exc})")
            job = sampler.run(bound, shots=shots)
            job_id = job.job_id()
            print(f"[IBM Quantum] Job {job_id} submitted to {backend_used}. Waiting in queue...", flush=True)
            result = job.result()
        except Exception as exc:
            print(f"[Safety] QPU job failed ({exc}); using the local simulator instead.")
            backend_used, job_id = "Local StatevectorSampler (QPU job failed)", "LOCAL-SIM"
    if result is None:
        logical = [template.assign_parameters(t) for t in tuned]
        result = StatevectorSampler(seed=42).run(logical, shots=shots).result()

    outputs = []
    for pub in result:
        counts = pub.data.meas.get_counts()
        outputs.append((counts, {"backend": backend_used, "job_id": job_id, "depth": isa.depth(), "n2q": n2q,
                                 "circuit": template, "gate_counts": dict(isa.count_ops()), "reps": reps,
                                 "shots": shots}))
    return outputs

# ==============================================================================
# 5. RESULT DECODER (with safety check)
# ==============================================================================
BASELINE_BITS = [0] * 12   # BEFORE: standard flight, all 12 levers off
PALETTE = ["#2563eb", "#e11d48", "#059669", "#d97706"]

def decode_mission_result(rocket, mission, qubo, counts, diag):
    c_bits, c_energy = solve_classical_exact(qubo)
    c_bs = "".join(map(str, c_bits[::-1]))

    # Best sampled plan that also passes the loading-safety check; baseline is the last-resort safe plan.
    safe = []
    for bs in counts:
        bits = [int(b) for b in bs[::-1]]                 # Qiskit bitstrings are little-endian
        if capacity_ok(rocket, mission, bits):
            safe.append((bs, bits, qubo.objective.evaluate(bits)))
    if safe:
        top_bs, q_bits, q_energy = min(safe, key=lambda x: x[2])
    else:
        q_bits, top_bs, q_energy = BASELINE_BITS, "0" * 12 + "*", qubo.objective.evaluate(BASELINE_BITS)

    match = 100.0 if abs(q_energy - c_energy) < 1e-9 else (
        max(0.0, min(100.0, 100.0 * q_energy / c_energy)) if c_energy < 0 else 0.0)

    baseline = evaluate_plan(rocket, mission, BASELINE_BITS)
    baseline["energy"] = qubo.objective.evaluate(BASELINE_BITS)
    quantum = evaluate_plan(rocket, mission, q_bits)
    quantum["energy"] = q_energy
    classical = evaluate_plan(rocket, mission, c_bits)
    classical["energy"] = c_energy

    return {
        "mission_name": mission["name"], "rocket": mission["rocket"], "orbit": mission["orbit"],
        "bitstring": top_bs, "classical_bitstring": c_bs, "q_bits": q_bits,
        "active": [f"{pid} {name}" for b, (pid, name, _) in zip(q_bits, PARAMETERS) if b],
        "match_pct": match, "optimum_shots_pct": 100.0 * counts.get(c_bs, 0) / diag["shots"],
        "backend": diag["backend"], "job_id": diag["job_id"], "circuit": diag["circuit"],
        "gate_counts": diag["gate_counts"], "depth": diag["depth"], "n2q": diag["n2q"], "reps": diag["reps"],
        "baseline": baseline, "quantum": quantum, "classical": classical,
    }

# ==============================================================================
# 6. THREE WINDOWS: CIRCUIT, BAR CHART, BEFORE/AFTER SLOPE CHART (nothing is saved)
# ==============================================================================
def plot_circuit(res):
    fig = plt.figure(figsize=(17, 9.5))
    grid = fig.add_gridspec(2, 1, height_ratios=[3, 1.1], hspace=0.08)
    ax = fig.add_subplot(grid[0])
    ax_key = fig.add_subplot(grid[1])
    ax_key.axis("off")
    try:
        res["circuit"].draw("mpl", ax=ax, fold=-1, style="iqp")
    except ImportError:   # pylatexenc missing: text drawing instead of a crash
        print("[Notice] For the colour circuit run: python -m pip install pylatexenc")
        ax.axis("off")
        ax.text(0.5, 0.5, str(res["circuit"].draw("text", fold=-1)), family="monospace",
                fontsize=7, linespacing=1.0, ha="center", va="center", transform=ax.transAxes)
    for k, (pid, name, desc) in enumerate(PARAMETERS):   # qubit key, 3 columns of 4
        ax_key.text(0.02 + 0.33 * (k // 4), 0.88 - 0.24 * (k % 4), f"{pid}  {name}: {desc}",
                    fontsize=9.5, transform=ax_key.transAxes, va="top")
    gates = ", ".join(f"{k}:{v}" for k, v in sorted(res["gate_counts"].items()) if k not in ("measure", "barrier", "delay"))
    fig.suptitle(f"12-qubit parameterised QAOA circuit, p = {res['reps']} (transpiled once: depth {res['depth']}, "
                 f"{res['n2q']} two-qubit gates)\nTranspiled gates: {gates}", fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.04, right=0.99, top=0.9, bottom=0.02)
    return fig

def plot_bar_chart(results):
    panels = [("time_s", "Ascent Time (s)", 1.0), ("fuel_kg", "Propellant Burned (tonnes)", 1e-3),
              ("cost_musd", "Mission Cost ($M)", 1.0)]
    names = [r["mission_name"] for r in results]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, (key, title, scale) in zip(axes, panels):
        before = [r["baseline"][key] * scale for r in results]
        after = [r["quantum"][key] * scale for r in results]
        b1 = ax.bar(x - 0.19, before, 0.38, color="#94a3b8", label="Before (all 12 levers off)")
        b2 = ax.bar(x + 0.19, after, 0.38, color="#2563eb", label="After (12-qubit QAOA)")
        for bars in (b1, b2):
            for bar in bars:
                ax.annotate(f"{bar.get_height():,.1f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("UC-099 Multi-Mission Results: Before vs After QAOA", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig

def plot_slope_charts(results):
    panels = [("time_s", "Ascent Time (s)", 1.0), ("fuel_kg", "Propellant Burned (tonnes)", 1e-3),
              ("cost_musd", "Mission Cost ($M)", 1.0), ("energy", "QUBO Energy (lower = better)", 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(20, 7))
    for ax, (key, title, scale) in zip(axes, panels):
        dp = 2 if key == "energy" else 1
        for k, r in enumerate(results):
            col = PALETTE[k % len(PALETTE)]
            b, a, c = r["baseline"][key] * scale, r["quantum"][key] * scale, r["classical"][key] * scale
            ax.plot([0, 1], [b, a], "-o", color=col, lw=2.6, ms=8, label=r["mission_name"], zorder=3)
            ax.scatter([1], [c], marker="D", s=70, facecolors="none", edgecolors=col, lw=1.8, zorder=4)
            chg = f" ({(a - b) / abs(b) * 100:+.1f}%)" if (b != 0 and key != "energy") else ""
            ax.annotate(f"{b:,.{dp}f}", (0, b), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", fontsize=9, color=col)
            ax.annotate(f"{a:,.{dp}f}{chg}", (1, a), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=9, color=col)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["BEFORE\n(all 12 off)", "AFTER\n(12-qubit QAOA)"], fontsize=10)
        ax.set_xlim(-0.75, 1.9)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="D", ls="", mfc="none", mec="gray"))
    labels.append("Classical exact optimum")
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle("UC-099 Before vs After Quantum Optimisation (slope view)", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    return fig

# ==============================================================================
# 7. MAIN
# ==============================================================================
if __name__ == "__main__":
    missions = {m: MISSIONS_DB[m] for m in MISSION_IDS}
    if CUSTOM_MISSION is not None:
        missions[CUSTOM_MISSION.get("mission_id", "M04")] = CUSTOM_MISSION

    print("=" * 90)
    print("  APSCHE UC-099: 12 QUBITS = 12 LAUNCH PARAMETERS (QAOA, one circuit, one QPU job)")
    print("=" * 90)

    problems = []
    for m_id, mission in missions.items():
        rocket = ROCKET_SPECS.get(mission["rocket"], ROCKET_SPECS["LVM3"])
        qubo, ising_op = build_qubo(rocket, mission)
        problems.append((m_id, mission, rocket, qubo, ising_op))

    outputs = run_qaoa_batch([p[4] for p in problems])

    all_results = []
    for (m_id, mission, rocket, qubo, _), (counts, diag) in zip(problems, outputs):
        res = decode_mission_result(rocket, mission, qubo, counts, diag)
        all_results.append(res)
        b, q = res["baseline"], res["quantum"]
        print(f"\n[{m_id}] {res['mission_name']} ({res['rocket']} -> {res['orbit']}) | Bitstring (q11..q00): {res['bitstring']}")
        print(f"      Levers ON ({q['active_count']}/12): {', '.join(res['active']) or 'none'}")
        print(f"      Before: Time = {b['time_s']:.1f}s | Fuel = {b['fuel_kg']:,.0f} kg | Cost = ${b['cost_musd']:.2f}M")
        print(f"      After : Time = {q['time_s']:.1f}s | Fuel = {q['fuel_kg']:,.0f} kg | Cost = ${q['cost_musd']:.2f}M")
        print(f"      Change: Time {100 * (q['time_s'] / b['time_s'] - 1):+.1f}% | Fuel {100 * (q['fuel_kg'] / b['fuel_kg'] - 1):+.1f}% | "
              f"Cost {100 * (q['cost_musd'] / b['cost_musd'] - 1):+.1f}%")
        print(f"      Safety: payload loading {q['load_pct']:.1f}% of capacity (limit {MASS_MARGIN * 100:.0f}%) -> "
              f"{'OK' if q['capacity_ok'] else 'FAIL'}")
        print(f"      Verify: energy match to classical optimum = {res['match_pct']:.1f}% | "
              f"shots on exact optimum = {res['optimum_shots_pct']:.2f}% (random guessing = {100 / 4096:.3f}%)")
        print(f"      Backend: {res['backend']} | Job: {res['job_id']}")

    print("\n" + "=" * 90)
    print(f"{'Mission':<16} | {'Rocket':<9} | {'Levers':<6} | {'Time(s)':<8} | {'Fuel(t)':<8} | {'Cost($M)':<8} | {'Match'}")
    print("-" * 90)
    for r in all_results:
        q = r["quantum"]
        print(f"{r['mission_name']:<16} | {r['rocket']:<9} | {q['active_count']:>2}/12  | {q['time_s']:<8.1f} | "
              f"{q['fuel_kg'] / 1000:<8.1f} | ${q['cost_musd']:<7.2f} | {r['match_pct']:.1f}%")
    print("=" * 90)

    plot_circuit(all_results[0])
    plot_bar_chart(all_results)
    plot_slope_charts(all_results)
    plt.show()
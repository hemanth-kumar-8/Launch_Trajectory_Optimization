# qaic_uc099_12problems.py
# APSCHE UC-099: 12-Qubit = 12 Distinct Aerospace Optimization Sub-Problems
# Single-File, Transpile-Once QAOA Solver for IBM Quantum Hardware (QAIC Amaravati)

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
# 1. CONFIGURATION: SECURE IBM HARDWARE CREDENTIALS & MISSION SELECTION
# ==============================================================================
# Recommended: set via OS environment variables or QiskitRuntimeService.save_account()
IBM_QUANTUM_TOKEN = os.getenv("IBM_QUANTUM_TOKEN", None)
IBM_INSTANCE_CRN = os.getenv("IBM_INSTANCE_CRN", None)
IBM_BACKEND_NAME = None  # None = auto-select least busy 12+ qubit IBM processor

MISSION_IDS = ["M01", "M02", "M03"]  # Runs all 3 missions in ONE IBM batch job
CUSTOM_MISSION = None  # Optional override dict for a 4th mission at runtime

# ==============================================================================
# 2. ROCKET SPECS, MISSION DATABASE & 12 DISTINCT OPTIMIZATION PROBLEMS
# ==============================================================================
ROCKET_SPECS = {
    "Falcon 9": {"liftoff_mass_kg": 549000, "dry_mass_kg": 25600, "isp_sec": 311.0, "base_cost_musd": 69.75, "reusable": True},
    "LVM3":     {"liftoff_mass_kg": 640000, "dry_mass_kg": 52000, "isp_sec": 335.0, "base_cost_musd": 60.00, "reusable": False},
    "PSLV-XL":  {"liftoff_mass_kg": 320000, "dry_mass_kg": 30000, "isp_sec": 285.0, "base_cost_musd": 25.00, "reusable": False},
}

MISSIONS_DB = {
    "M01": {
        "name": "Chandrayaan-3", "rocket": "LVM3", "orbit": "HEO",
        "altitude_km": 36500, "payload_kg": 3900, "weather": "Clear", "risk": "Low",
        "weights": {"time": 0.35, "fuel": 0.45, "cost": 0.20},
    },
    "M02": {
        "name": "Starlink-Group6", "rocket": "Falcon 9", "orbit": "LEO",
        "altitude_km": 550, "payload_kg": 17400, "weather": "Clear", "risk": "Low",
        "weights": {"time": 0.20, "fuel": 0.45, "cost": 0.35},
    },
    "M03": {
        "name": "Aditya-L1", "rocket": "PSLV-XL", "orbit": "HEO",
        "altitude_km": 19500, "payload_kg": 1480, "weather": "Cloudy", "risk": "Medium",
        "weights": {"time": 0.30, "fuel": 0.40, "cost": 0.30},
    },
}

WEATHER_PENALTY = {"Clear": 1.00, "Cloudy": 1.05, "Windy": 1.15, "Storm": 1.40}
RISK_PENALTY = {"Low": 1.00, "Medium": 1.10, "High": 1.25, "Critical": 1.50}

# 12 Qubits -> 12 Distinct Optimization Problems (1 = Enable Optimization, 0 = Standard)
PROBLEMS_12Q = [
    ("q00", "Early Azimuth Launch Window",      -22.0,   -400, -0.30),
    ("q01", "Max-Q Aerodynamic Throttle-Down",  +14.0,  -3200, -0.45),
    ("q02", "Early Gravity-Turn Pitch Kick",    -18.0,  -2800, -0.35),
    ("q03", "Cryogenic Propellant Sub-Cooling",  -6.0,  -4100, +1.20),
    ("q04", "Reusable Booster Landing Reserve", +12.0,  +6500, -14.50),
    ("q05", "Upper-Stage Ballistic Coast Arc",  +35.0,  -2600, -0.30),
    ("q06", "Precision Inclination Trim Burn",   +8.0,   +900, -0.80),
    ("q07", "Rideshare CubeSat Pack A",          +5.0,  +1400, -3.50),
    ("q08", "Rideshare MicroSat Adapter B",      +9.0,  +2700, -5.80),
    ("q09", "Early Payload Fairing Jettison",    -7.0,  -1500, -0.20),
    ("q10", "Wind-Shear Guidance Compensation",  -9.0,   +450, -0.40),
    ("q11", "Continuous Relay Telemetry Link",   -4.0,   +150, +0.35),
]

# ==============================================================================
# 3. 12-PROBLEM QUBO BUILDER & PHYSICAL MISSION EVALUATOR
# ==============================================================================
def build_12problem_qubo(rocket_spec, mission):
    """Encodes 12 distinct aerospace optimization sub-problems onto qubits q0..q11."""
    w = mission["weights"]
    qp = QuadraticProgram(name=f"UC099_12Problems_{mission['name']}")
    for i in range(12):
        qp.binary_var(name=f"x_{i}")

    weather_mult = WEATHER_PENALTY.get(mission["weather"], 1.0)
    risk_mult = RISK_PENALTY.get(mission["risk"], 1.0)
    max_cap = rocket_spec["liftoff_mass_kg"] * 0.036
    payload_ratio = float(mission["payload_kg"]) / max_cap

    linear = {}
    for i, (_, _, dt, df, dc) in enumerate(PROBLEMS_12Q):
        # Normalized weighted score (negative = net mission improvement when activated)
        score = (
            w["time"] * (dt / 30.0) * weather_mult
            + w["fuel"] * (df / 4000.0) * weather_mult
            + w["cost"] * (dc / 6.0) * risk_mult
        )
        # Physical feasibility guards per problem
        if i == 4 and not rocket_spec["reusable"]:
            score += 6.0  # Expendable rockets (LVM3/PSLV) cannot recover first stage
        if i == 7 and payload_ratio > 0.88:
            score += 4.5  # Exceeds mass margin for CubeSat rideshare
        if i == 8 and payload_ratio > 0.78:
            score += 5.5  # Exceeds mass margin for MicroSat adapter
        if i == 10 and mission["weather"] in ("Windy", "Storm"):
            score -= 0.65  # Strongly favors wind-shear guidance in bad weather
        linear[f"x_{i}"] = score

    # Cross-problem physical couplings (two-qubit RZZ interactions)
    quadratic = {
        ("x_7", "x_8"): 0.70,   # Carrying both rideshares simultaneously penalizes mass margin
        ("x_4", "x_8"): 0.80,   # Booster landing fuel reserve + MicroSat adapter conflict
        ("x_1", "x_9"): 0.45,   # Max-Q throttle-down delays optimal fairing jettison altitude
        ("x_3", "x_5"): -0.25,  # Synergy: sub-cooled propellant pairs well with ballistic coast
        ("x_0", "x_2"): -0.18,  # Synergy: early azimuth window + early gravity turn
    }

    qp.minimize(linear=linear, quadratic=quadratic)
    qubo = QuadraticProgramToQubo().convert(qp)
    ising_op, offset = qubo.to_ising()
    return qubo, ising_op, offset

def evaluate_12problem_plan(rocket_spec, mission, bits):
    """Computes total Ascent Time (s), Fuel Burned (kg), and Cost ($M) for a 12-bit plan."""
    weather_mult = WEATHER_PENALTY.get(mission["weather"], 1.0)
    risk_mult = RISK_PENALTY.get(mission["risk"], 1.0)
    alt_factor = 1.0 + float(mission["altitude_km"]) / 45000.0

    # Baseline physical values before activating any of the 12 optimizations
    time_s = 520.0 * alt_factor * weather_mult
    fuel_kg = (rocket_spec["liftoff_mass_kg"] - rocket_spec["dry_mass_kg"]) * 0.90 * weather_mult
    cost_musd = rocket_spec["base_cost_musd"] * risk_mult

    # Apply physical deltas for each activated problem (bit == 1)
    for bit, (_, _, dt, df, dc) in zip(bits, PROBLEMS_12Q):
        if bit == 1:
            time_s += dt
            fuel_kg += df
            cost_musd += dc

    # Additional coupling fuel penalty if both rideshares are active
    if bits[7] == 1 and bits[8] == 1:
        fuel_kg += 1800.0

    extra_mass = (600.0 if bits[7] else 0.0) + (1400.0 if bits[8] else 0.0)
    capacity_ok = (float(mission["payload_kg"]) + extra_mass) <= (rocket_spec["liftoff_mass_kg"] * 0.036)

    return {
        "time_s": max(time_s, 180.0),
        "fuel_kg": max(fuel_kg, 50000.0),
        "cost_musd": max(cost_musd, 5.0),
        "active_count": sum(bits),
        "capacity_ok": capacity_ok,
    }

# ==============================================================================
# 4. CLASSICAL EXACT SOLVER & TRANSPILE-ONCE 12-QUBIT QAOA BATCH ENGINE
# ==============================================================================
def solve_classical_exact(qubo):
    """Brute-forces all 2^12 = 4,096 combinations classically for exact benchmarking."""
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

def build_parameterised_circuit(pairs, reps):
    """Builds ONE symbolic 12-qubit circuit shared across all missions."""
    h = ParameterVector("h", 12)
    J = ParameterVector("J", len(pairs))
    gamma, beta = ParameterVector("g", reps), ParameterVector("b", reps)
    qc = QuantumCircuit(12)
    qc.h(range(12))
    for layer in range(reps):
        cost = QuantumCircuit(12, name="cost")
        for i in range(12):
            cost.rz(2 * gamma[layer] * h[i], i)
        for k, (i, j) in enumerate(pairs):
            cost.rzz(2 * gamma[layer] * J[k], i, j)
        mixer = QuantumCircuit(12, name="mixer")
        mixer.rx(2 * beta[layer], range(12))
        qc.append(cost.to_gate(label=f"Cost(g{layer + 1}; h, J)"), range(12))
        qc.append(mixer.to_gate(label=f"Mixer(b{layer + 1})"), range(12))
    qc.measure_all()
    return qc, {"h": h, "J": J, "gamma": gamma, "beta": beta}

def mission_values(params, pairs, ising_op):
    h, J = ising_coefficients(ising_op)
    values = {params["h"][i]: h.get(i, 0.0) for i in range(12)}
    values.update({params["J"][k]: J.get(pair, 0.0) for k, pair in enumerate(pairs)})
    return values

def tune_angles(template, params, values, ising_op):
    circuit = template.remove_final_measurements(inplace=False).decompose().assign_parameters(values)
    order = list(params["beta"]) + list(params["gamma"])
    estimator = StatevectorEstimator()

    def energy_loss(x):
        bound = circuit.assign_parameters(dict(zip(order, x)))
        return float(estimator.run([(bound, ising_op)]).result()[0].data.evs)

    np.random.seed(42)
    res = minimize(energy_loss, np.random.uniform(0, np.pi, len(order)), method="COBYLA", options={"maxiter": 180})
    return dict(zip(order, res.x))

def run_qaoa_batch(ising_ops, reps=2, shots=2048, ibm_token=None, backend_name=None):
    """Transpiles the 12-qubit circuit ONCE, binds all missions, and runs in a single job."""
    pairs = sorted(set().union(*(ising_coefficients(op)[1] for op in ising_ops)))
    template, params = build_parameterised_circuit(pairs, reps)

    backend, backend_used = None, "Local StatevectorSampler"
    if ibm_token:
        try:
            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as IBM_Sampler
            service = QiskitRuntimeService(channel="ibm_quantum_platform", token=ibm_token, instance=IBM_INSTANCE_CRN)
            backend = (service.backend(backend_name) if backend_name
                       else service.least_busy(operational=True, simulator=False, min_num_qubits=12))
            backend_used = backend.name
        except Exception as exc:
            print(f"[Fallback Notice] IBM QPU unavailable ({exc}); using Local Simulator.")
            backend_used = "Local StatevectorSampler (fallback)"

    target = {"backend": backend} if backend else {"basis_gates": ["rz", "sx", "x", "cx"]}
    isa_circuit = generate_preset_pass_manager(optimization_level=3, **target).run(template)
    print(f"[Transpile] 12-qubit circuit transpiled ONCE (depth={isa_circuit.depth()}, params={len(template.parameters)})")

    bound, tuned = [], []
    for ising_op in ising_ops:
        values = mission_values(params, pairs, ising_op)
        angles = tune_angles(template, params, values, ising_op)
        bound.append(isa_circuit.assign_parameters({**values, **angles}))
        tuned.append(angles)

    job_id = "LOCAL-SIM"
    if backend:
        try:
            job = IBM_Sampler(mode=backend).run(bound, shots=shots)
            job_id = job.job_id()
            print(f"[IBM Quantum Live] Job {job_id} submitted to {backend_used}. Waiting...", flush=True)
            result = job.result()
        except Exception as exc:
            print(f"[Fallback Notice] IBM job failed ({exc}); switching to Local Simulator.")
            backend, backend_used, job_id = None, "Local StatevectorSampler (fallback)", "LOCAL-SIM"
            bound = [template.assign_parameters({**mission_values(params, pairs, op), **a})
                     for op, a in zip(ising_ops, tuned)]
    if not backend:
        result = StatevectorSampler(seed=42).run(bound, shots=shots).result()

    outputs = []
    for pub_result in result:
        counts = pub_result.data.meas.get_counts()
        outputs.append((counts, {
            "backend": backend_used, "job_id": job_id, "depth": isa_circuit.depth(),
            "circuit": template, "gate_counts": dict(isa_circuit.count_ops()), "reps": reps
        }))
    return outputs

# ==============================================================================
# 5. RESULT DECODER & VISUALIZATION SUITE
# ==============================================================================
BASELINE_BITS = [0] * 12  # BEFORE: All 12 optimization switches off (standard flight)
PALETTE = ["#2563eb", "#e11d48", "#059669", "#d97706"]

def decode_mission_result(rocket_spec, mission, qubo, counts, diag):
    c_bits, c_energy = solve_classical_exact(qubo)

    # Lowest-energy sampled bitstring (all 4,096 states are feasible in 12-problem binary encoding)
    candidates = []
    for bs in counts:
        bits = [int(b) for b in bs[::-1]]
        candidates.append((bs, bits, qubo.objective.evaluate(bits)))
    top_bs, q_bits, q_energy = min(candidates, key=lambda x: x[2])

    # Handle negative QUBO energies properly when computing optimality match
    gap = abs(q_energy - c_energy)
    match_pct = 100.0 if gap < 1e-6 else max(0.0, 100.0 - (gap / (abs(c_energy) + 1e-6)) * 100.0)

    baseline = evaluate_12problem_plan(rocket_spec, mission, BASELINE_BITS)
    baseline["energy"] = qubo.objective.evaluate(BASELINE_BITS)
    quantum = evaluate_12problem_plan(rocket_spec, mission, q_bits)
    quantum["energy"] = q_energy
    classical = evaluate_12problem_plan(rocket_spec, mission, c_bits)
    classical["energy"] = c_energy

    active_labels = [f"{q_id} ({name})" for bit, (q_id, name, _, _, _) in zip(q_bits, PROBLEMS_12Q) if bit == 1]

    return {
        "mission_name": mission["name"], "rocket": mission["rocket"], "orbit": mission["orbit"],
        "bitstring": top_bs, "classical_bitstring": "".join(map(str, c_bits[::-1])),
        "active_problems": active_labels, "match_pct": match_pct,
        "backend": diag["backend"], "job_id": diag["job_id"],
        "circuit": diag["circuit"], "gate_counts": diag["gate_counts"],
        "depth": diag["depth"], "reps": diag["reps"],
        "baseline": baseline, "quantum": quantum, "classical": classical,
    }

def plot_slope_charts(results):
    panels = [("time_s", "Ascent Time (s)", 1.0),
              ("fuel_kg", "Propellant Burned (tonnes)", 1e-3),
              ("cost_musd", "Mission Cost ($M)", 1.0),
              ("energy", "QUBO Energy (lower = better)", 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(20, 7))
    for ax, (key, title, scale) in zip(axes, panels):
        dp = 3 if key == "energy" else 1
        for k, r in enumerate(results):
            col = PALETTE[k % len(PALETTE)]
            b, a, c = r["baseline"][key] * scale, r["quantum"][key] * scale, r["classical"][key] * scale
            ax.plot([0, 1], [b, a], "-o", color=col, lw=2.6, ms=8, label=r["mission_name"], zorder=3)
            ax.scatter([1], [c], marker="D", s=70, facecolors="none", edgecolors=col, lw=1.8, zorder=4)
            chg = ((a - b) / abs(b) * 100) if b != 0 else 0.0
            ax.annotate(f"{b:,.{dp}f}", (0, b), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", fontsize=9, color=col)
            ax.annotate(f"{a:,.{dp}f} ({chg:+.0f}%)", (1, a), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=9, color=col)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["BEFORE\n(all 12 off)", "AFTER\n(12-Qubit QAOA)"], fontsize=10)
        ax.set_xlim(-0.75, 1.9)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="D", ls="", mfc="none", mec="gray", label="Classical exact optimum"))
    labels.append("Classical exact optimum")
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle("UC-099 (12 Qubits = 12 Optimization Problems): Before vs After", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    return fig

def plot_circuit(res):
    fig, ax = plt.subplots(figsize=(17, 7))
    try:
        res["circuit"].draw("mpl", ax=ax, fold=-1, style="iqp")
    except ImportError:
        ax.axis("off")
        ax.text(0.5, 0.5, str(res["circuit"].draw("text", fold=-1)), family="monospace",
                fontsize=7, ha="center", va="center", transform=ax.transAxes)
    gates = ", ".join(f"{k}:{v}" for k, v in sorted(res["gate_counts"].items()) if k not in ("measure", "barrier"))
    fig.suptitle(f"12-Qubit (12-Problem) Parameterised QAOA Circuit | p={res['reps']}, depth={res['depth']}\n"
                 f"Transpiled gates: {gates}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig

# ==============================================================================
# 6. MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    missions_to_run = {m: MISSIONS_DB[m] for m in MISSION_IDS}
    if CUSTOM_MISSION is not None:
        missions_to_run[CUSTOM_MISSION.get("mission_id", "M04")] = CUSTOM_MISSION

    qaoa_reps = 1 if IBM_QUANTUM_TOKEN else 2
    all_results = []

    print("=" * 88)
    print("  APSCHE UC-099: 12-QUBIT = 12 DISTINCT AEROSPACE OPTIMIZATION PROBLEMS (QAOA)")
    print("=" * 88)

    problems = []
    for m_id, mission in missions_to_run.items():
        r_spec = ROCKET_SPECS.get(mission["rocket"], ROCKET_SPECS["LVM3"])
        qubo, ising_op, _ = build_12problem_qubo(r_spec, mission)
        problems.append((m_id, mission, r_spec, qubo, ising_op))

    outputs = run_qaoa_batch([pr[4] for pr in problems], reps=qaoa_reps, shots=2048,
                             ibm_token=IBM_QUANTUM_TOKEN, backend_name=IBM_BACKEND_NAME)

    for (m_id, mission, r_spec, qubo, _), (counts, diag) in zip(problems, outputs):
        res = decode_mission_result(r_spec, mission, qubo, counts, diag)
        all_results.append(res)
        b, q = res["baseline"], res["quantum"]

        print(f"\n[{m_id}] {res['mission_name']} ({res['rocket']} -> {res['orbit']}) | Bitstring (q11..q0): {res['bitstring']}")
        print(f"      Activated ({q['active_count']}/12 problems): {', '.join(res['active_problems'])}")
        print(f"      Before: Time = {b['time_s']:.1f}s | Fuel = {b['fuel_kg']:,.0f} kg | Cost = ${b['cost_musd']:.2f}M")
        print(f"      After : Time = {q['time_s']:.1f}s | Fuel = {q['fuel_kg']:,.0f} kg | Cost = ${q['cost_musd']:.2f}M")
        print(f"      Change: Time {100*(q['time_s']/b['time_s']-1):+.1f}% | Fuel {100*(q['fuel_kg']/b['fuel_kg']-1):+.1f}% | "
              f"Cost {100*(q['cost_musd']/b['cost_musd']-1):+.1f}%")
        print(f"      Verify: Classical Match = {res['match_pct']:.1f}% | Capacity OK = {q['capacity_ok']} | Backend = {res['backend']} ({res['job_id']})")

    print("\n" + "=" * 88)
    print(f"{'Mission':<16} | {'Rocket':<9} | {'Active':<7} | {'Time(s)':<8} | {'Fuel(t)':<8} | {'Cost($M)':<8} | {'Match'}")
    print("-" * 88)
    for r in all_results:
        q = r["quantum"]
        print(f"{r['mission_name']:<16} | {r['rocket']:<9} | {q['active_count']}/12    | "
              f"{q['time_s']:<8.1f} | {q['fuel_kg']/1000:<8.1f} | ${q['cost_musd']:<7.2f} | {r['match_pct']:.1f}%")
    print("=" * 88)

    plot_circuit(all_results[0])
    plot_slope_charts(all_results)
    plt.show()

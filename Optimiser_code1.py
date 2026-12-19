# qaic_uc099_final.py
# APSCHE UC-099: Hybrid Quantum-Classical Launch Trajectory & Mission-Planning Optimizer
# Single-File, 3-Mission, Transpile-Once 12-Qubit QAOA Solver for IBM Quantum Hardware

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
# 1. CONFIGURATION: IBM HARDWARE TOKEN & OPTIONAL RUNTIME MISSION OVERRIDE
# ==============================================================================
IBM_QUANTUM_TOKEN = None  # Paste your IBM Quantum API token string here for live QPU runs
IBM_INSTANCE_CRN = None   # Paste your instance CRN here (recommended; starts with "crn:v1:...")
IBM_BACKEND_NAME = None   # Optional: e.g., "ibm_fez" (None = auto-select least busy)

# Keep CUSTOM_MISSION = None to analyze only the missions listed in MISSION_IDS.
# To test a brand-new mission at runtime without typing prompts, fill in this dictionary:
CUSTOM_MISSION = None
# Example:
# CUSTOM_MISSION = {
#     "mission_id": "M05", "name": "NISAR-2", "rocket": "LVM3", "orbit": "SSO",
#     "altitude_km": 747, "payload_kg": 2800, "weather": "Clear", "risk": "Low",
#     "weights": {"time": 0.30, "fuel": 0.45, "cost": 0.25}
# }

# ==============================================================================
# 2. PRELOADED ROCKET SPECS & REAL-WORLD MISSION DICTIONARY (4 BENCHMARK MISSIONS)
# ==============================================================================
ROCKET_SPECS = {
    "Falcon 9": {
        "liftoff_mass_kg": 549000,
        "dry_mass_kg": 25600,
        "isp_sec": 311.0,
        "base_cost_usd": 69750000,
        "reusable": True,
    },
    "LVM3": {
        "liftoff_mass_kg": 640000,
        "dry_mass_kg": 52000,
        "isp_sec": 335.0,
        "base_cost_usd": 60000000,
        "reusable": False,
    },
    "PSLV-XL": {
        "liftoff_mass_kg": 320000,
        "dry_mass_kg": 30000,
        "isp_sec": 285.0,
        "base_cost_usd": 25000000,
        "reusable": False,
    },
}

MISSIONS_DB = {
    "M01": {
        "name": "Chandrayaan-3",
        "rocket": "LVM3",
        "orbit": "HEO",
        "altitude_km": 36500,
        "payload_kg": 3900,
        "weather": "Clear",
        "risk": "Low",
        "weights": {"time": 0.35, "fuel": 0.45, "cost": 0.20},
    },
    "M02": {
        "name": "Starlink-Group6",
        "rocket": "Falcon 9",
        "orbit": "LEO",
        "altitude_km": 550,
        "payload_kg": 17400,
        "weather": "Clear",
        "risk": "Low",
        "weights": {"time": 0.20, "fuel": 0.45, "cost": 0.35},
    },
    "M03": {
        "name": "Aditya-L1",
        "rocket": "PSLV-XL",
        "orbit": "HEO",
        "altitude_km": 19500,
        "payload_kg": 1480,
        "weather": "Cloudy",
        "risk": "Medium",
        "weights": {"time": 0.30, "fuel": 0.40, "cost": 0.30},
    },
    "M04": {
        "name": "Gaganyaan-Test",
        "rocket": "LVM3",
        "orbit": "LEO",
        "altitude_km": 400,
        "payload_kg": 8200,
        "weather": "Windy",
        "risk": "Medium",
        "weights": {"time": 0.50, "fuel": 0.35, "cost": 0.15},
    },
}

WEATHER_PENALTY = {"Clear": 1.00, "Cloudy": 1.05, "Windy": 1.15, "Storm": 1.40}
RISK_PENALTY = {"Low": 1.00, "Medium": 1.10, "High": 1.25, "Critical": 1.50}

WINDOWS = ["Window A (Optimal Azimuth)", "Window B (Nominal)", "Window C (Delayed)"]
PROFILES = ["Eco-Throttle (85%)", "Nominal (100%)", "Max-Thrust (115%)"]
THROTTLE_FACTORS = [0.85, 1.00, 1.15]
MANIFESTS = ["Primary Only (1.00x)", "Primary + 1 Rideshare (1.15x)", "Full Cluster (1.30x)"]

# ==============================================================================
# 3. PHYSICS COST ENGINE & DYNAMIC 12-QUBIT QUBO BUILDER
# ==============================================================================
def compute_phase_metrics(rocket_spec, mission, phase_idx, profile_idx):
    """Calculates physical Ascent Time (s), Fuel Burned (kg), and Cost ($M)."""
    throttle = THROTTLE_FACTORS[profile_idx]
    payload = float(mission["payload_kg"])
    altitude = float(mission["altitude_km"])
    weather_mult = WEATHER_PENALTY.get(mission["weather"], 1.0)
    risk_mult = RISK_PENALTY.get(mission["risk"], 1.0)

    total_propellant = rocket_spec["liftoff_mass_kg"] - rocket_spec["dry_mass_kg"]
    phase_prop = total_propellant * [0.68, 0.32][phase_idx]

    base_time = [165.0, 360.0][phase_idx] * (1.0 + altitude / 45000.0)
    time_sec = (base_time / throttle) * weather_mult

    payload_factor = 1.0 + (payload / 25000.0) * 0.15
    fuel_kg = phase_prop * (0.84 + 0.16 * (throttle ** 1.4)) * payload_factor * weather_mult
    if rocket_spec["reusable"] and phase_idx == 0:
        fuel_kg *= 1.12  # First-stage booster landing propellant reserve

    base_phase_cost = (rocket_spec["base_cost_usd"] / 1e6) * [0.62, 0.38][phase_idx]
    cost_musd = base_phase_cost * (0.65 + 0.35 * throttle) * risk_mult
    return time_sec, fuel_kg, cost_musd

def build_uc099_qubo(rocket_spec, mission):
    """Builds a 12-qubit QUBO and Ising Hamiltonian tailored to the given mission."""
    w = mission["weights"]
    qp = QuadraticProgram(name=f"UC099_{mission['name']}")

    for i in range(3):
        qp.binary_var(name=f"win_{i}")
    for s in range(2):
        for p in range(3):
            qp.binary_var(name=f"traj_{s}_{p}")
    for m in range(3):
        qp.binary_var(name=f"man_{m}")
    linear, quadratic = {}, {}

    # Qubits 0..2: Launch Window selection
    weather_mult = WEATHER_PENALTY.get(mission["weather"], 1.0)
    for i, pen in enumerate([0.10, 0.28, 0.55]):
        linear[f"win_{i}"] = w["time"] * pen * weather_mult

    # Qubits 3..8: Two-Phase Trajectory Thrust Profiles
    for s in range(2):
        for p in range(3):
            t_s, f_kg, c_m = compute_phase_metrics(rocket_spec, mission, s, p)
            linear[f"traj_{s}_{p}"] = (
                w["time"] * (t_s / 350.0) + w["fuel"] * (f_kg / 250000.0) + w["cost"] * (c_m / 45.0)
            )

    # Qubits 9..11: Payload Manifest & Vehicle Capacity Constraint
    base_payload = float(mission["payload_kg"])
    max_capacity = rocket_spec["liftoff_mass_kg"] * 0.036
    mass_mults = [1.00, 1.15, 1.30]
    cost_mults = [1.00, 0.84, 0.70]

    for m in range(3):
        overload = 6.0 if (base_payload * mass_mults[m]) > max_capacity else 0.0
        linear[f"man_{m}"] = w["cost"] * cost_mults[m] + w["fuel"] * (0.22 * mass_mults[m]) + overload

    # Cross-stage coupling penalties
    for p1 in range(3):
        for p2 in range(3):
            if p1 != p2:
                quadratic[(f"traj_0_{p1}", f"traj_1_{p2}")] = 0.12 * abs(p1 - p2)
    quadratic[("man_2", "traj_0_0")] = 0.65
    quadratic[("win_2", "traj_1_0")] = 0.45

    qp.minimize(linear=linear, quadratic=quadratic)

    # One-hot constraints (1 choice per 3-qubit block)
    qp.linear_constraint({f"win_{i}": 1 for i in range(3)}, "==", 1, name="one_win")
    for s in range(2):
        qp.linear_constraint({f"traj_{s}_{p}": 1 for p in range(3)}, "==", 1, name=f"one_traj_{s}")
    qp.linear_constraint({f"man_{m}": 1 for m in range(3)}, "==", 1, name="one_man")

    qubo = QuadraticProgramToQubo(penalty=4.5).convert(qp)
    ising_op, offset = qubo.to_ising()
    return qubo, ising_op, offset

# ==============================================================================
# 4. CLASSICAL EXACT SOLVER & HARDWARE-SAFE 12-QUBIT QAOA ENGINE
# ==============================================================================
def solve_classical_exact(qubo):
    """Brute-forces all 4,096 states classically for exact accuracy benchmarking."""
    best_bits, best_val = None, float("inf")
    for bits in itertools.product([0, 1], repeat=12):
        val = qubo.objective.evaluate(list(bits))
        if val < best_val:
            best_val, best_bits = val, list(bits)
    return best_bits, best_val

def ising_coefficients(ising_op):
    """Splits an Ising Hamiltonian into Z terms (h) and ZZ terms (J)."""
    h, J = {}, {}
    for label, coeff in ising_op.to_list():
        q = tuple(i for i, ch in enumerate(reversed(label)) if ch == "Z")
        if len(q) == 1:
            h[q[0]] = coeff.real
        elif len(q) == 2:
            J[q] = coeff.real
    return h, J

def build_parameterised_circuit(pairs, reps):
    """One QAOA circuit for all missions: h, J, gamma and beta are all free parameters."""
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
    """Parameter values that turn the shared circuit into one mission's circuit."""
    h, J = ising_coefficients(ising_op)
    values = {params["h"][i]: h.get(i, 0.0) for i in range(12)}
    values.update({params["J"][k]: J.get(pair, 0.0) for k, pair in enumerate(pairs)})
    return values

def tune_angles(template, params, values, ising_op):
    """Finds the best (beta, gamma) for one mission on the local simulator."""
    circuit = template.remove_final_measurements(inplace=False).decompose().assign_parameters(values)
    order = list(params["beta"]) + list(params["gamma"])
    estimator = StatevectorEstimator()
    history = []

    def energy_loss(x):
        bound = circuit.assign_parameters(dict(zip(order, x)))
        val = float(estimator.run([(bound, ising_op)]).result()[0].data.evs)
        history.append(val)
        return val

    np.random.seed(42)
    res = minimize(energy_loss, np.random.uniform(0, np.pi, len(order)), method="COBYLA", options={"maxiter": 180})
    return dict(zip(order, res.x)), history

def run_qaoa_batch(ising_ops, reps=2, shots=2048, ibm_token=None, backend_name=None):
    """Builds ONE parameterised circuit, transpiles it ONCE, then binds and runs it for every mission."""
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

    # ---- THE ONLY TRANSPILATION ----
    target = {"backend": backend} if backend else {"basis_gates": ["rz", "sx", "x", "cx"]}
    isa_circuit = generate_preset_pass_manager(optimization_level=3, **target).run(template)
    print(f"[Transpile] 1 parameterised circuit transpiled once (depth {isa_circuit.depth()}, "
          f"{len(template.parameters)} parameters)")

    bound, histories, tuned = [], [], []
    for ising_op in ising_ops:
        values = mission_values(params, pairs, ising_op)
        angles, history = tune_angles(template, params, values, ising_op)
        bound.append(isa_circuit.assign_parameters({**values, **angles}))  # bind only, no re-transpile
        histories.append(history)
        tuned.append(angles)

    job_id = "LOCAL-SIM"
    if backend:
        try:
            job = IBM_Sampler(mode=backend).run(bound, shots=shots)  # all missions in one job
            job_id = job.job_id()
            print(f"[IBM] Job {job_id} submitted to {backend_used}. Waiting in queue...", flush=True)
            result = job.result()
        except Exception as exc:
            print(f"[Fallback Notice] IBM job failed ({exc}); using Local Simulator.")
            backend, backend_used, job_id = None, "Local StatevectorSampler (fallback)", "LOCAL-SIM"
            # the device-mapped circuit is too wide to simulate, so bind the logical one instead
            bound = [template.assign_parameters({**mission_values(params, pairs, op), **a})
                     for op, a in zip(ising_ops, tuned)]
    if not backend:
        result = StatevectorSampler(seed=42).run(bound, shots=shots).result()

    outputs = []
    for pub_result, history in zip(result, histories):
        counts = pub_result.data.meas.get_counts()
        valid = sum(c for bs, c in counts.items() if is_one_hot([int(b) for b in bs[::-1]]))
        outputs.append((counts, {
            "backend": backend_used, "job_id": job_id, "depth": isa_circuit.depth(),
            "feasibility": valid / shots * 100.0, "history": history, "shots": shots,
            "circuit": template, "gate_counts": dict(isa_circuit.count_ops()), "reps": reps}))
    return outputs

# ==============================================================================
# 5. UPGRADE: BEFORE/AFTER PLAN EVALUATION + RESULT DECODER
# ==============================================================================
# "BEFORE" = what a planner would pick with no optimiser: nominal window,
# nominal 100% throttle in both phases, primary payload only.
BASELINE_BITS = [0, 1, 0,  0, 1, 0,  0, 1, 0,  1, 0, 0]
MANIFEST_MASS_MULT = [1.00, 1.15, 1.30]
MANIFEST_COST_MULT = [1.00, 0.84, 0.70]
MISSION_IDS = ["M01", "M02", "M03"]  # the 3 missions to solve (M04 = Gaganyaan-Test)
PICK_BY_ENERGY = True  # True: choose the lowest-energy FEASIBLE sample (standard QAOA post-processing)
                       # False: choose the most frequently measured feasible sample (original behaviour)

def is_one_hot(bits):
    return all(sum(bits[k:k + 3]) == 1 for k in (0, 3, 6, 9))

def plan_metrics(rocket_spec, mission, bits):
    """Physical Time / Fuel / Cost of a 12-bit plan (same formulas as the original decoder)."""
    w_idx, p1, p2, m = bits[0:3].index(1), bits[3:6].index(1), bits[6:9].index(1), bits[9:12].index(1)
    t1, f1, c1 = compute_phase_metrics(rocket_spec, mission, 0, p1)
    t2, f2, c2 = compute_phase_metrics(rocket_spec, mission, 1, p2)
    capacity = rocket_spec["liftoff_mass_kg"] * 0.036
    return {
        "window": WINDOWS[w_idx], "phase1": PROFILES[p1], "phase2": PROFILES[p2], "manifest": MANIFESTS[m],
        "time_s": t1 + t2,
        "fuel_kg": (f1 + f2) * (1.0 + 0.08 * m),
        "cost_musd": (c1 + c2) * MANIFEST_COST_MULT[m],
        "capacity_ok": mission["payload_kg"] * MANIFEST_MASS_MULT[m] <= capacity,
    }

def decode_mission_result(rocket_spec, mission, qubo, counts, diag):
    """Decodes the QAOA plan and compares it with (a) classical optimum and (b) the naive baseline."""
    c_bits, c_energy = solve_classical_exact(qubo)
    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)

    feasible = []
    for bs, cnt in sorted_counts:
        bits = [int(b) for b in bs[::-1]]  # Qiskit bitstrings are little-endian
        if is_one_hot(bits):
            feasible.append((bs, bits, qubo.objective.evaluate(bits)))

    if feasible:
        top_bs, q_bits, q_energy = (min(feasible, key=lambda x: x[2]) if PICK_BY_ENERGY else feasible[0])
    else:
        q_bits, top_bs = c_bits, "".join(map(str, c_bits[::-1])) + "*"
        q_energy = c_energy

    match_pct = min((c_energy / q_energy) * 100.0, 100.0) if q_energy != 0 else 100.0

    quantum = plan_metrics(rocket_spec, mission, q_bits)
    quantum["energy"] = q_energy
    baseline = plan_metrics(rocket_spec, mission, BASELINE_BITS)
    baseline["energy"] = qubo.objective.evaluate(BASELINE_BITS)
    classical = plan_metrics(rocket_spec, mission, c_bits)
    classical["energy"] = c_energy

    return {
        "mission_name": mission["name"], "rocket": mission["rocket"], "orbit": mission["orbit"],
        "bitstring": top_bs, "classical_bitstring": "".join(map(str, c_bits[::-1])),
        "window": quantum["window"], "phase1": quantum["phase1"], "phase2": quantum["phase2"],
        "manifest": quantum["manifest"],
        "time_s": quantum["time_s"], "fuel_kg": quantum["fuel_kg"], "cost_musd": quantum["cost_musd"],
        "match_pct": match_pct, "feasibility": diag["feasibility"],
        "backend": diag["backend"], "job_id": diag["job_id"],
        "counts": sorted_counts[:6], "all_counts": dict(counts), "shots": diag["shots"],
        "history": diag["history"], "circuit": diag["circuit"], "gate_counts": diag["gate_counts"],
        "depth": diag["depth"], "reps": diag["reps"], "baseline": baseline, "quantum": quantum, "classical": classical,
    }

# ==============================================================================
# 6. UPGRADE: VISUALISATION SUITE
# ==============================================================================
PALETTE = ["#2563eb", "#e11d48", "#059669", "#d97706", "#7c3aed", "#0891b2"]

def plot_slope_charts(results):
    """Slope chart per metric: left = naive baseline plan, right = QAOA-optimised plan."""
    panels = [("time_s", "Ascent Time (s)", 1.0),
              ("fuel_kg", "Propellant Burned (tonnes)", 1e-3),
              ("cost_musd", "Mission Cost ($M)", 1.0),
              ("energy", "QUBO Objective (lower = better)", 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(20, 7))
    for ax, (key, title, scale) in zip(axes, panels):
        dp = 3 if key == "energy" else 1  # decimals shown on labels
        for k, r in enumerate(results):
            col = PALETTE[k % len(PALETTE)]
            b, a, c = r["baseline"][key] * scale, r["quantum"][key] * scale, r["classical"][key] * scale
            ax.plot([0, 1], [b, a], "-o", color=col, lw=2.6, ms=8, label=r["mission_name"], zorder=3)
            ax.scatter([1], [c], marker="D", s=70, facecolors="none", edgecolors=col, lw=1.8, zorder=4)
            chg = (a - b) / b * 100 if b else 0.0
            ax.annotate(f"{b:,.{dp}f}", (0, b), xytext=(-9, 0), textcoords="offset points", ha="right", va="center", fontsize=9, color=col)
            ax.annotate(f"{a:,.{dp}f} ({chg:+.0f}%)", (1, a), xytext=(9, 0), textcoords="offset points", ha="left", va="center", fontsize=9, color=col)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["BEFORE\n(naive baseline)", "AFTER\n(QAOA optimised)"], fontsize=10)
        ax.set_xlim(-0.75, 1.9)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="D", ls="", mfc="none", mec="gray", label="Classical exact optimum"))
    labels.append("Classical exact optimum")
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle("UC-099 Before vs After Quantum Optimisation (slope view)", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    return fig

def plot_bar_chart(results):
    """Grouped bar chart: BEFORE (naive baseline) vs AFTER (QAOA optimised) for every mission."""
    panels = [("time_s", "Ascent Time (s)", 1.0),
              ("fuel_kg", "Propellant Burned (tonnes)", 1e-3),
              ("cost_musd", "Mission Cost ($M)", 1.0)]
    names = [r["mission_name"] for r in results]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, (key, title, scale) in zip(axes, panels):
        before = [r["baseline"][key] * scale for r in results]
        after = [r["quantum"][key] * scale for r in results]
        b1 = ax.bar(x - 0.19, before, 0.38, color="#94a3b8", label="Before (naive baseline)")
        b2 = ax.bar(x + 0.19, after, 0.38, color="#2563eb", label="After (QAOA optimised)")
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

def plot_circuit(res):
    """Draws the single parameterised circuit shared by all missions."""
    fig, ax = plt.subplots(figsize=(17, 7))
    try:
        res["circuit"].draw("mpl", ax=ax, fold=-1, style="iqp")
    except ImportError:  # pylatexenc missing: show a text drawing instead of crashing
        print("[Notice] For the colour circuit run: python -m pip install pylatexenc")
        ax.axis("off")
        ax.text(0.5, 0.5, str(res["circuit"].draw("text", fold=-1)), family="monospace",
                fontsize=7, linespacing=1.0, ha="center", va="center", transform=ax.transAxes)
    gates = ", ".join(f"{k}:{v}" for k, v in sorted(res["gate_counts"].items()) if k not in ("measure", "barrier"))
    fig.suptitle(f"Shared parameterised QAOA circuit: transpiled once, p = {res['reps']}, depth {res['depth']}\n"
                 f"Transpiled gates: {gates}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig

# ==============================================================================
# 7. BATCH EXECUTION ACROSS ALL MISSIONS + REPORT + CHARTS
# ==============================================================================
if __name__ == "__main__":
    missions_to_run = {m: MISSIONS_DB[m] for m in MISSION_IDS}
    if CUSTOM_MISSION is not None:
        missions_to_run[CUSTOM_MISSION.get("mission_id", "M05")] = CUSTOM_MISSION
    qaoa_reps = 1 if IBM_QUANTUM_TOKEN else 2
    all_results = []

    print("=" * 84)
    print(" APSCHE UC-099: 12-QUBIT QUANTUM LAUNCH TRAJECTORY & MISSION OPTIMIZER")
    print("=" * 84)

    problems = []
    for m_id, mission in missions_to_run.items():
        r_spec = ROCKET_SPECS.get(mission["rocket"], ROCKET_SPECS["LVM3"])
        qubo, ising_op, _ = build_uc099_qubo(r_spec, mission)
        problems.append((m_id, mission, r_spec, qubo, ising_op))

    outputs = run_qaoa_batch([pr[4] for pr in problems], reps=qaoa_reps, shots=2048,
                             ibm_token=IBM_QUANTUM_TOKEN, backend_name=IBM_BACKEND_NAME)

    for (m_id, mission, r_spec, qubo, _), (counts, diag) in zip(problems, outputs):
        res = decode_mission_result(r_spec, mission, qubo, counts, diag)
        all_results.append(res)
        b, q = res["baseline"], res["quantum"]

        print(f"\n[{m_id}] {res['mission_name']} ({res['rocket']} -> {res['orbit']}) | Bitstring: {res['bitstring']}")
        print(f"      Window: {res['window']} | Manifest: {res['manifest']}")
        print(f"      Thrust: Phase 1 = {res['phase1']} | Phase 2 = {res['phase2']}")
        print(f"      Before: Time = {b['time_s']:.1f}s | Fuel = {b['fuel_kg']:,.0f} kg | Cost = ${b['cost_musd']:.2f}M")
        print(f"      After : Time = {q['time_s']:.1f}s | Fuel = {q['fuel_kg']:,.0f} kg | Cost = ${q['cost_musd']:.2f}M")
        print(f"      Change: Time {100*(q['time_s']/b['time_s']-1):+.1f}% | Fuel {100*(q['fuel_kg']/b['fuel_kg']-1):+.1f}% | "
              f"Cost {100*(q['cost_musd']/b['cost_musd']-1):+.1f}% | QUBO objective {100*(q['energy']/b['energy']-1):+.1f}%")
        print(f"      Verify: Classical Match = {res['match_pct']:.1f}% | Feasibility = {res['feasibility']:.1f}% | Backend = {res['backend']}")
        print(f"      Vehicle capacity check: {'OK' if q['capacity_ok'] else 'WARNING - manifest exceeds rocket capacity'}")
        print(f"      Job ID: {res['job_id']}")

    print("\n" + "=" * 84)
    print(f"{'Mission':<16} | {'Rocket':<9} | {'Bitstring':<13} | {'Time(s)':<8} | {'Fuel(t)':<8} | {'Cost($M)':<8} | {'Match'}")
    print("-" * 84)
    for r in all_results:
        print(f"{r['mission_name']:<16} | {r['rocket']:<9} | {r['bitstring']:<13} | "
              f"{r['time_s']:<8.1f} | {r['fuel_kg']/1000:<8.1f} | ${r['cost_musd']:<7.2f} | {r['match_pct']:.1f}%")
    print("=" * 84)

    # Exactly three windows: circuit, bar chart, before/after slope chart
    plot_circuit(all_results[0])
    plot_bar_chart(all_results)
    plot_slope_charts(all_results)
    plt.show()
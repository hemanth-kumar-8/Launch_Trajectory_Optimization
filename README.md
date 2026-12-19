# Launch_Trajectory_Optimization
# Quantum Launch Trajectory & Mission-Planning Optimizer 

**Hybrid Quantum-Classical Optimization Pipeline for Aerospace Launch Trajectories using 12-Qubit QAOA on IBM Quantum Hardware**  
*Developed for the Quantum AI & Innovation Centre (QAIC), Amaravati Quantum Valley*

---

##  Overview

Space launch trajectory and mission planning requires balancing tightly coupled physical, environmental, and economic constraints—such as propellant mass, ascent time, dynamic pressure (Max-Q), atmospheric wind shear, payload capacity, and mission cost.

This repository implements **APSCHE Use Case UC-099** using a **Hybrid Quantum-Classical Architecture**:
1. **Classical Physics Layer:** Evaluates baseline ascent time, propellant consumption, and launch cost across real vehicle profiles (**ISRO LVM3**, **SpaceX Falcon 9**, and **ISRO PSLV-XL**).
2. **12-Qubit QUBO & Ising Formulation:** Maps **12 distinct aerospace optimization parameters** onto **12 individual qubits (`q00`–`q11`)** arranged in a hardware-friendly 1D linear chain (`zero SWAP gates` on IBM heavy-hex processors).
3. **Transpile-Once Parameterized QAOA Engine:** Builds a single symbolic `ParameterVector` QAOA circuit, optimizes variational angles \((\beta, \gamma)\) locally via `COBYLA`, transpiles once (`optimization_level=3`), and executes all benchmark missions in **one batch job** on real IBM Quantum superconducting hardware (`SamplerV2`) with Dynamical Decoupling and Twirling enabled.
4. **Classical Verification & Visualization:** Benchmarks quantum results against a brute-force classical solver over all \(2^{12} = 4,096\) states and generates Before vs. After comparison charts.

---

## 12-Qubit Parameter Mapping (`q00` – `q11`)

Each qubit acts as a binary optimization control (`1` = Activate Optimization, `0` = Standard Flight Profile):

| Qubit | Aerospace Parameter | Optimization Control (`1` = Active) |
| :--- | :--- | :--- |
| **`q00`** | **Launch Window** | Optimal orbital-plane azimuth window shift |
| **`q01`** | **Launch Angle** | Early gravity-turn pitch kick to reduce gravity drag |
| **`q02`** | **Thrust** | Max-Q aerodynamic throttle-down bucket |
| **`q03`** | **Specific Impulse (\(I_{sp}\))** | Cryogenic propellant sub-cooling / mixture boost |
| **`q04`** | **Fuel Mass** | Propellant reserve & upper-stage ballistic coast arc |
| **`q05`** | **Rocket Mass** | Early payload fairing / stage mass jettison |
| **`q06`** | **Payload Mass** | Secondary CubeSat rideshare allocation (with 92% mass-margin guard) |
| **`q07`** | **Target Altitude** | Fuel-efficient Hohmann orbit insertion profile |
| **`q08`** | **Delta-V (\(\Delta v\))** | Earth-rotation velocity assist trajectory |
| **`q09`** | **Wind Speed** | Active wind-shear pitch/yaw guidance compensation |
| **`q10`** | **Temperature** | Atmospheric density & cryogenic boil-off trim |
| **`q11`** | **Launch Cost & Risk** | Cost-risk trade-off guard against mission risk surcharges |

---

## Benchmark Results (3 Real-World Missions)

Executed via a single batch run (`2,048` shots per mission, transpiled depth `28`, `44` two-qubit gates, `~3.6s / 0.06 RU` on IBM Quantum):

| Mission | Launch Vehicle | Target Orbit | Active Levers | Ascent Time (Before → After) | Fuel Burned (Before → After) | Mission Cost (Before → After) | Classical Match |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Chandrayaan-3** | ISRO LVM3 | HEO (`36,500 km`) | **8 / 12** | `941.8s` → `914.5s` (**-2.9%**) | `529.2t` → `473.2t` (**-10.6%**) | `$60.00M` → `$59.60M` (**-0.7%**) | **100.0%** |
| **Starlink-Group6** | SpaceX Falcon 9 | LEO (`550 km`) | **7 / 12** | `526.4s` → `503.6s` (**-4.3%**) | `471.1t` → `427.7t` (**-9.2%**) | `$69.75M` → `$72.83M` (**+4.4%**) | **100.0%** |
| **Aditya-L1** | ISRO PSLV-XL | HEO (`19,500 km`) | **9 / 12** | `782.6s` → `745.3s` (**-4.8%**) | `274.1t` → `250.0t` (**-8.8%**) | `$27.50M` → `$25.79M` (**-6.2%**) | **100.0%** |

---

##  Installation & Setup

### 1. Clone the Repository & Create a Virtual Environment
```bash
git clone <your-repo-url>
cd Launch-Trajectory-and-Mission-Planning-Optimization
python -m venv .venv
```

Activate the environment:
* **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
* **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### 2. Install Dependencies
```bash
pip install qiskit qiskit-ibm-runtime qiskit-optimization scipy numpy matplotlib pylatexenc
```

---

## How to Run

### Option A: Local Statevector Simulator (No API Token Required)
```bash
python Optimiser_12code.py
```

### Option B: Real IBM Quantum Hardware (IBM Quantum Cloud / QAIC)
Set your IBM Quantum credentials as environment variables (never hardcode tokens in source files):

* **Windows (PowerShell):**
  ```powershell
  \$env:IBM_INSTANCE_CRN="your_ibm_instance_crn"
  \$env:IBM_QUANTUM_TOKEN="your_ibm_api_token"
  python Optimiser_12code.py
  ```
* **Linux / macOS:**
  ```bash
  export IBM_INSTANCE_CRN="your_ibm_instance_crn"
  export IBM_QUANTUM_TOKEN="your_ibm_api_token"
  python Optimiser_12code.py
  ```

The script automatically connects to `ibm_quantum_platform`, selects the least-busy 12+ qubit superconducting processor, submits all three missions in one `SamplerV2` job, and displays:
1. **Trained 12-Qubit Parameterized QAOA Circuit Diagram**
2. **Multi-Mission Before vs. After Grouped Bar Chart**
3. **4-Panel Before vs. After Slope Comparison Chart** (Time, Fuel, Cost, and QUBO Energy)

---

## Built-In Hardware Safety Guards
* **Zero-SWAP 1D Chain Topology:** Consecutive qubit couplings (`q00`–`q11`) map natively onto IBM heavy-hex processors.
* **Gate & Runtime Caps:** Automatically falls back to the local simulator if two-qubit gates exceed `80` or QPU time exceeds `300s`.
* **Error Suppression:** Enables Dynamical Decoupling (`XpXm`) and Gate/Measurement Twirling on real hardware runs.

---

## 📄 License
Developed for academic and research demonstration under **APSCHE Quantum Use Case UC-099**.

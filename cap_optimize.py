"""
Calculate a capacitor bank for a coil with a current rise and flat top.
Kenneth Petersen
18/08/2026
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

# First specify some constants for the system that we use later

# Capacitor module
C_module = 92  # Capacitance [F]
V_module = 162  # Voltage [V]
ESR_SAFETY_FACTOR = 2 # Specified in the datasheet to be 2
R_ESR_module = ESR_SAFETY_FACTOR*12.2e-3  # 1 s ESR [ohm]
I_peak_module = 3.15e3  # Peak current [A]

# Half bridge: FZ3600R17HE4 values at 3600 A
V_CE_sat = 2.45  # Upper IGBT voltage drop [V]
V_F = 1.95  # Lower antiparallel-diode voltage drop [V]

# Coil requirement and geometry
MMF_target = 3.8e6  # Required ampere-turns [A turns]
n_coils = 16  # Coils connected in series
COIL_HEIGHT = 1.43  # Height of one turn [m]
COIL_WIDTH = 1.39  # Width of one turn [m]

CONNECTION_CONDUCTOR_COUNT = 1  # Connections use the cross-section of one turn (idk what we will do irl.)
LENGTH_CONNECTION_M = 25  # Total length of connections outside of actual coil[m]
WINDING_STACK_MM = 40  # Dimension shared between the turns (full height of busbar(s))[mm]
CONDUCTOR_WIDTH_MM = 100  # Width of each turn (busbar width)[mm]
INSULATION_MM = 1  # Insulation between turns [mm]
COPPER_RESISTIVITY = 1.71e-8  # Oxygen-free copper at 20 C [ohm m]
COPPER_DENSITY = 8960  # Copper density [kg/m^3]
COPPER_PRICE_EUR_PER_KG = 14.4534 # This is just an estimate we will make coils out of it so price will be quite a bit higher...

# Capacitor-bank cabinets
MODULES_PER_CABINET = 10    # How many modules fit inside one cabinet from skeleton
CABINET_COST_EUR = 40_000   # An estimate price of a cabinet, todo is get a better quote from skeleton
COPPER_ADDED_PERCENTAGES = (0, 10, 15, 20, 25, 30, 40, 50, 80, 100, 150, 200, 300) # The list we iterate over for copper to add to our coil

# Known inductance used to estimate other turn counts with L proportional to N^2
L_ref = 1.6e-3  # Inductance at N_ref [H]
N_ref = 3 # The amount of turns this inductance is defined at

# This is where the coil paramters are calculated based on the constants, with the ability to do it for more copper or less turns
def calculate_coil(n_turns, copper_added_percent=0):
    # Insulation is subtracted from the fixed 40 mm winding stack. The remaining
    # copper thickness is divided equally among all turns.
    available_copper_stack_mm = WINDING_STACK_MM - (n_turns - 1) * INSULATION_MM
    copper_thickness_per_turn_mm = available_copper_stack_mm / n_turns

    # Added copper is represented by extra conductor width; the shared stack stays 40 mm.
    conductor_width_mm = CONDUCTOR_WIDTH_MM * (1 + copper_added_percent / 100)
    A_copper_turn_mm2 = conductor_width_mm * copper_thickness_per_turn_mm
    A_connection_mm2 = A_copper_turn_mm2 * CONNECTION_CONDUCTOR_COUNT

    # All winding turns and connections carry the same series current.
    length_per_turn = 2 * (COIL_HEIGHT + COIL_WIDTH)
    l_winding = n_coils * n_turns * length_per_turn
    l_connection = LENGTH_CONNECTION_M
    l_conductor_total = l_winding + l_connection

    R_winding = COPPER_RESISTIVITY * l_winding / (A_copper_turn_mm2 * 1e-6)
    R_connection = COPPER_RESISTIVITY * l_connection / (A_connection_mm2 * 1e-6)
    R_coil = R_winding + R_connection

    m_copper_winding_kg = COPPER_DENSITY * l_winding * A_copper_turn_mm2 * 1e-6
    m_copper_connection_kg = COPPER_DENSITY * l_connection * A_connection_mm2 * 1e-6
    m_copper_kg = m_copper_winding_kg + m_copper_connection_kg

    # MMF = total turns * current. The module count is rounded up to stay within the module current rating.
    I_target = MMF_target / (n_coils * n_turns)
    n_parallel_min = int(np.ceil(I_target / I_peak_module))
    L_coil = L_ref * (n_turns / N_ref) ** 2

    return {
        "n_turns": n_turns,
        "copper_added_percent": copper_added_percent,
        "available_copper_stack_mm": available_copper_stack_mm,
        "copper_thickness_per_turn_mm": copper_thickness_per_turn_mm,
        "conductor_width_mm": conductor_width_mm,
        "A_copper_turn_mm2": A_copper_turn_mm2,
        "A_connection_mm2": A_connection_mm2,
        "l_winding": l_winding,
        "l_connection": l_connection,
        "l_conductor_total": l_conductor_total,
        "m_copper_winding_kg": m_copper_winding_kg,
        "m_copper_connection_kg": m_copper_connection_kg,
        "m_copper_kg": m_copper_kg,
        "R_winding": R_winding,
        "R_connection": R_connection,
        "R_coil": R_coil,
        "L_coil": L_coil,
        "I_target": I_target,
        "n_parallel_min": n_parallel_min,
    }

# Simple helper for i(t) uncontrolled
def uncontrolled_current(t, I_scale, s1, s2):
    return I_scale * (np.exp(s1 * t) - np.exp(s2 * t))

# Helper for i(t) freewheeling in low side diode. The current decays to zero with a time constant of L/R, but the diode voltage drop offsets the current by V_F/R.
def diode_freewheel_current(t, I_freewheel_0, R_coil, L_coil):
    # Phase-3 KVL: L_coil * di/dt + R_coil * i + V_F = 0.
    I_diode_offset = V_F / R_coil
    I_coil = (I_freewheel_0 + I_diode_offset) * np.exp(-t * R_coil / L_coil) - I_diode_offset
    return np.maximum(I_coil, 0.0) # go to zero and stay there, don't go negative


# Work out when the diode freewheel current reaches zero and how much energy was in the coil when it started
def calculate_diode_freewheel(coil, I_freewheel_0):
    R_coil = coil["R_coil"]
    L_coil = coil["L_coil"]

    tau_RL = L_coil / R_coil
    t_freewheel = tau_RL * np.log1p(I_freewheel_0 * R_coil / V_F)
    E_L_freewheel_0 = 0.5 * L_coil * I_freewheel_0**2
    return {
        "I_freewheel_0": I_freewheel_0,
        "tau_RL": tau_RL,
        "t_freewheel": t_freewheel,
        "E_L_freewheel_0": E_L_freewheel_0,
    }


# Combine the modules into one bank: parallel adds capacitance and current, series adds voltage and ESR
def calculate_capacitor_bank(n_parallel, n_series):
    return {
        "n_parallel": n_parallel,
        "n_series": n_series,
        "n_modules": n_parallel * n_series,
        "C_bank": C_module * n_parallel / n_series,
        "V_C0": V_module * n_series,
        "I_peak_bank": I_peak_module * n_parallel,
        "R_ESR_bank": R_ESR_module * n_series / n_parallel,
    }


# Calculate one full pulse: uncontrolled current rise, PWM flat top, then freewheel through the diode
def calculate_discharge(n_parallel, n_series, coil):
    bank = calculate_capacitor_bank(n_parallel, n_series)
    C_bank = bank["C_bank"]
    V_C0 = bank["V_C0"]
    I_peak_bank = bank["I_peak_bank"]
    R_ESR_bank = bank["R_ESR_bank"]

    I_target = coil["I_target"]
    L_coil = coil["L_coil"]
    R_total = coil["R_coil"] + R_ESR_bank
    V_drive_0 = V_C0 - V_CE_sat

    if V_drive_0 <= 0 or I_target > I_peak_bank: # If we don't have enough voltage or current, we can't reach the target.
        return None

    # For an overdamped series RLC circuit, alpha > omega_0 and the response has two real roots.
    alpha = R_total / (2 * L_coil)
    omega_0 = 1 / np.sqrt(L_coil * C_bank)
    if alpha <= omega_0:
        return None

    beta = np.sqrt(alpha**2 - omega_0**2)
    s1 = -alpha + beta
    s2 = -alpha - beta
    I_scale = V_drive_0 / (2 * L_coil * beta)

    # Find the time when the current peaks (di/dt = 0) for a brent upper limit.
    t_peak = np.log(s2 / s1) / (s1 - s2)
    I_peak = uncontrolled_current(t_peak, I_scale, s1, s2)
    if I_peak < I_target: # Couldn't even reach
        return None

    # Use the brentq method to find t_target when the current reaches setpoint.
    t_target = brentq(lambda t: uncontrolled_current(t, I_scale, s1, s2) - I_target, 0, t_peak)

    # Charge removed during the rise is the integral of current. Capacitor voltage is V_C = V_C0 - Q/C.
    Q_rise = I_scale * ((np.exp(s1 * t_target) - 1) / s1 - (np.exp(s2 * t_target) - 1) / s2)
    V_C_target = V_C0 - Q_rise / C_bank

    E_C0 = 0.5 * C_bank * V_C0**2
    E_rise = 0.5 * C_bank * (V_C0**2 - V_C_target**2)

    # V_pwm_offset is an algebraic offset in the flat-top PWM duty-cycle equation,
    # not a voltage across one physical component. The flat top ends at 100% duty cycle.
    V_on_path_drop = I_target * R_ESR_bank + V_CE_sat
    V_freewheel_drop = V_F
    V_pwm_offset = V_on_path_drop - V_freewheel_drop
    V_flat_load = I_target * coil["R_coil"] + V_freewheel_drop
    P_flat_equivalent = I_target * V_flat_load
    V_C_min = V_on_path_drop + I_target * coil["R_coil"]
    t_flat = 0.0 if V_C_target <= V_C_min else C_bank * ((V_C_target - V_pwm_offset) ** 2 - V_flat_load**2) / (2 * P_flat_equivalent)
    t_flat_end = t_target + t_flat

    # Phase 3: disconnect the capacitor and let the coil discharge through the diode.
    # Current is continuous at the transition, so freewheeling starts at I_target.
    freewheel = calculate_diode_freewheel(coil, I_target)
    V_C_disconnect = V_C_min if t_flat > 0 else V_C_target
    t_current_zero = t_flat_end + freewheel["t_freewheel"]

    return {
        "coil": coil,
        **bank,
        "I_scale": I_scale,
        "s1": s1,
        "s2": s2,
        "t_peak": t_peak,
        "I_peak": I_peak,
        "t_target": t_target,
        "V_C_target": V_C_target,
        "E_C0": E_C0,
        "E_rise": E_rise,
        "V_pwm_offset": V_pwm_offset,
        "P_flat_equivalent": P_flat_equivalent,
        "V_C_min": V_C_min,
        "t_flat": t_flat,
        "t_flat_end": t_flat_end,
        **freewheel,
        "V_C_disconnect": V_C_disconnect,
        "t_current_zero": t_current_zero,
    }


def calculate_energy_losses(result):
    """Return capacitor ESR, IGBT, coil, and diode energy losses for one complete pulse."""
    coil = result["coil"]
    I_target = coil["I_target"]
    s1, s2, t1 = result["s1"], result["s2"], result["t_target"]
    integral_I2_rise = result["I_scale"]**2 * (
        np.expm1(2 * s1 * t1) / (2 * s1)
        - 2 * np.expm1((s1 + s2) * t1) / (s1 + s2)
        + np.expm1(2 * s2 * t1) / (2 * s2)
    )
    Q_rise = result["C_bank"] * (result["V_C0"] - result["V_C_target"])
    t_IGBT_on_flat = result["C_bank"] * (result["V_C_target"] - result["V_C_disconnect"]) / I_target
    Q_freewheel = I_target * coil["L_coil"] / coil["R_coil"] - V_F * result["t_freewheel"] / coil["R_coil"]
    E_diode_freewheel = V_F * Q_freewheel

    E_ESR_loss = result["R_ESR_bank"] * (integral_I2_rise + I_target**2 * t_IGBT_on_flat)
    E_IGBT_loss = V_CE_sat * (Q_rise + I_target * t_IGBT_on_flat)
    E_coil_loss = coil["R_coil"] * (integral_I2_rise + I_target**2 * result["t_flat"])
    E_coil_loss += result["E_L_freewheel_0"] - E_diode_freewheel
    E_diode_loss = I_target * V_F * (result["t_flat"] - t_IGBT_on_flat) + E_diode_freewheel
    E_cap_used = 0.5 * result["C_bank"] * (result["V_C0"]**2 - result["V_C_disconnect"]**2)
    return {"E_cap_used": E_cap_used, "E_ESR_loss": E_ESR_loss, "E_IGBT_loss": E_IGBT_loss,
            "E_coil_loss": E_coil_loss, "E_diode_loss": E_diode_loss}


# For each series count, add parallel modules until the bank gives us the requested flat-top time
def optimize_banks(coil, t_flat_target=1.0, n_series_max=6, n_parallel_max=1000):
    options = {}
    V_C_min_without_ESR = coil["I_target"] * coil["R_coil"] + V_CE_sat

    for n_series in range(1, n_series_max + 1):
        options[n_series] = None
        if n_series * V_module <= V_C_min_without_ESR:
            continue

        for n_parallel in range(coil["n_parallel_min"], n_parallel_max + 1):
            result = calculate_discharge(n_parallel, n_series, coil)
            if result is not None and result["t_flat"] >= t_flat_target:
                options[n_series] = result
                break

    return options


# From the working banks just pick the one with the fewest modules
def find_best_bank(options):
    feasible_options = [result for result in options.values() if result is not None]
    return min(feasible_options, key=lambda result: result["n_modules"], default=None)


# Cabinets are bought as complete cabinets so always round the module count up
def calculate_cabinet_count(n_modules, modules_per_cabinet=MODULES_PER_CABINET):
    return (n_modules + modules_per_cabinet - 1) // modules_per_cabinet


# Run every turns/copper combination and collect the coil, bank and cabinet costs for comparing later
def calculate_tradeoff_data(copper_price_per_kg=COPPER_PRICE_EUR_PER_KG, n_turns_options=(1, 2, 3),
                            copper_percentages=COPPER_ADDED_PERCENTAGES,
                            t_flat_target=1.0, n_series_max=5, n_parallel_max=1000,
                            modules_per_cabinet=MODULES_PER_CABINET, cabinet_cost_eur=CABINET_COST_EUR):
    copper_percentages = tuple(sorted(copper_percentages))
    cases_by_turns = {}
    for n_turns in n_turns_options:
        cases = []
        for copper_added_percent in copper_percentages:
            coil = calculate_coil(n_turns, copper_added_percent)
            best_bank = find_best_bank(optimize_banks(coil, t_flat_target, n_series_max, n_parallel_max))

            n_modules = None if best_bank is None else best_bank["n_modules"]
            n_cabinets = None if n_modules is None else calculate_cabinet_count(n_modules, modules_per_cabinet)
            V_C_t2 = None if best_bank is None else best_bank["V_C_min"]
            cost_copper_eur = coil["m_copper_kg"] * copper_price_per_kg
            cost_cabinets_eur = None if n_cabinets is None else n_cabinets * cabinet_cost_eur
            cost_total_eur = None if cost_cabinets_eur is None else cost_copper_eur + cost_cabinets_eur

            cases.append({
                "copper_added_percent": copper_added_percent,
                "coil": coil,
                "best_bank": best_bank,
                "n_modules": n_modules,
                "n_cabinets": n_cabinets,
                "V_C_t2": V_C_t2,
                "cost_copper_eur": cost_copper_eur,
                "cost_cabinets_eur": cost_cabinets_eur,
                "cost_total_eur": cost_total_eur,
            })
        cases_by_turns[n_turns] = cases

    return {
        "copper_price_per_kg": copper_price_per_kg,
        "modules_per_cabinet": modules_per_cabinet,
        "cabinet_cost_eur": cabinet_cost_eur,
        "t_flat_target": t_flat_target,
        "cases_by_turns": cases_by_turns,
    }


# Print the full cost table and mark the cheapest amount of added copper for each turn count
def print_copper_cost_summary(copper_price_per_kg=COPPER_PRICE_EUR_PER_KG, n_turns_options=(1, 2, 3),
                              copper_percentages=COPPER_ADDED_PERCENTAGES,
                              t_flat_target=1.0, n_series_max=5, n_parallel_max=1000):
    tradeoff_data = calculate_tradeoff_data(
        copper_price_per_kg=copper_price_per_kg,
        n_turns_options=n_turns_options,
        copper_percentages=copper_percentages,
        t_flat_target=t_flat_target,
        n_series_max=n_series_max,
        n_parallel_max=n_parallel_max,
    )

    print(
        f"\nCost comparison: copper {copper_price_per_kg:.2f} EUR/kg; "
        f"{CABINET_COST_EUR / 1e3:.0f} kEUR per {MODULES_PER_CABINET}-module cabinet"
    )

    for n_turns, cases in tradeoff_data["cases_by_turns"].items():
        feasible_cases = [case for case in cases if case["best_bank"] is not None]
        if not feasible_cases:
            print(f"\n{n_turns} turn(s): no feasible bank")
            continue

        cheapest = min(feasible_cases, key=lambda case: case["cost_total_eur"])
        print(f"\n{n_turns} turn(s)")
        print(
            f"{'Added Cu':>8} | {'Cu mass':>8} | {'Capacitor bank':>32} | "
            f"{'V_C(t2)':>10} | {'Copper':>12} | {'Capacitors':>12} | {'Total':>12}"
        )
        print("-" * 122)

        for case in cases:
            if case["best_bank"] is None:
                print(f"+{case['copper_added_percent']:>6g}% | no feasible bank")
                continue

            marker = "  <-- cheapest" if case is cheapest else ""
            bank_text = (
                f"{case['best_bank']['n_series']}s x {case['best_bank']['n_parallel']}p, "
                f"{case['n_modules']} mod / {case['n_cabinets']} cab"
            )
            print(
                f"+{case['copper_added_percent']:>6g}% | "
                f"{case['coil']['m_copper_kg'] / 1e3:>6.2f} t | "
                f"{bank_text:>32} | "
                f"{case['V_C_t2']:>8.1f} V | "
                f"{case['cost_copper_eur'] / 1e3:>9.1f} kEUR | "
                f"{case['cost_cabinets_eur'] / 1e3:>9.1f} kEUR | "
                f"{case['cost_total_eur'] / 1e3:>9.1f} kEUR"
                f"{marker}"
            )

    return tradeoff_data


def print_energy_loss_summary(n_turns_options=(1, 2, 3), copper_added_percent=0, t_flat_target=1.0):
    """Print loss percentages for the best bank at one copper level."""
    print(f"\nEnergy losses at +{copper_added_percent}% copper (% of capacitor energy used)")
    print(f"{'Turns':>5} | {'Bank':>9} | {'Used':>10} | {'ESR':>7} | {'IGBT':>7} | {'Coil':>7} | {'Diode':>7}")
    for n_turns in n_turns_options:
        result = find_best_bank(optimize_banks(calculate_coil(n_turns, copper_added_percent), t_flat_target, 5, 1000))
        losses = calculate_energy_losses(result)
        percent = lambda name: 100 * losses[name] / losses["E_cap_used"]
        print(f"{n_turns:>5} | {result['n_series']}s x {result['n_parallel']}p | {losses['E_cap_used'] / 3.6e6:>7.2f} kWh | "
              f"{percent('E_ESR_loss'):>6.2f}% | {percent('E_IGBT_loss'):>6.2f}% | "
              f"{percent('E_coil_loss'):>6.2f}% | {percent('E_diode_loss'):>6.2f}%")


# A shorter printout if we only want to see the best bank for every coil option
def print_turn_copper_results(n_turns_options=(1, 2, 3), copper_percentages=COPPER_ADDED_PERCENTAGES,
                              t_flat_target=1.0, n_series_max=5, n_parallel_max=1000):
    print(f"\nCheapest banks for a {t_flat_target:.2f} s flat top")

    for n_turns in n_turns_options:
        for index, copper_added_percent in enumerate(copper_percentages):
            coil = calculate_coil(n_turns, copper_added_percent)

            if index == 0:
                print(f"\n{n_turns} turn(s): target {coil['I_target'] / 1e3:.1f} kA, minimum {coil['n_parallel_min']}p for current")

            best = find_best_bank(optimize_banks(coil, t_flat_target, n_series_max, n_parallel_max))
            if best is None:
                print(f"  +{copper_added_percent}% copper: no solution")
            else:
                print(f"  +{copper_added_percent}% copper: R = {coil['R_coil'] * 1e3:.3f} mOhm, best/cheapest = {best['n_series']}s x {best['n_parallel']}p = {best['n_modules']} modules, stop at V_C(t2) = {best['V_C_min']:.1f} V")


# Print the result for each series count before picking the bank with the fewest total modules
def print_bank_options(options, t_flat_target=1.0):
    print(f"Banks that provide at least {t_flat_target:.2f} s of flat top:")
    for n_series, result in options.items():
        if result is None:
            print(f"{n_series}s: no solution")
        else:
            print(f"{n_series}s: {result['n_parallel']}p, {result['n_modules']} modules, flat top {result['t_flat']:.2f} s")

    best = find_best_bank(options)
    if best is None:
        print("No feasible bank found")
    else:
        print(f"Best/cheapest: {best['n_parallel']}p x {best['n_series']}s, {best['n_modules']} modules, flat top {best['t_flat']:.2f} s")


# Print the useful electrical numbers from one discharge calculation
def print_results(result):
    if result is None:
        print("Couldn't reach target current")
        return

    coil = result["coil"]
    voltage_remaining = 100 * result["V_C_target"] / result["V_C0"]
    energy_spent_percent = 100 * result["E_rise"] / result["E_C0"]

    print(f"Coil: {coil['n_turns']} turn(s), +{coil['copper_added_percent']}% copper, R = {coil['R_coil'] * 1e3:.3f} mOhm, L = {coil['L_coil'] * 1e3:.3f} mH")
    print(f"Target current: {coil['I_target'] / 1e3:.1f} kA")
    print(f"Bank: {result['n_parallel']}p x {result['n_series']}s = {result['n_modules']} modules")
    print(f"Time to reach target current: {result['t_target']:.2f} s")
    print(f"Capacitor voltage at target current: {result['V_C_target']:.2f} V out of {result['V_C0']:.2f} V ({voltage_remaining:.2f}% remaining)")
    print(f"Energy spent reaching target current: {result['E_rise'] / 1e6:.2f} MJ out of {result['E_C0'] / 1e6:.2f} MJ ({energy_spent_percent:.2f}% spent)")
    print(f"Minimum voltage for target current: {result['V_C_min']:.2f} V")
    print(f"Maximum flat-top time: {result['t_flat']:.2f} s")
    print(f"Flat top ends at: {result['t_flat_end']:.2f} s")
    print(f"Diode freewheel time to 0 A: {result['t_freewheel']:.2f} s")
    print(f"Coil current reaches 0 A at: {result['t_current_zero']:.2f} s")
    print(f"Inductor energy at start of freewheel: {result['E_L_freewheel_0'] / 1e6:.2f} MJ")
    print(f"Peak current: {result['I_peak'] / 1e3:.2f} kA ({result['I_peak'] / result['n_parallel']:.2f} A per module)")
    print(f"Bank rating: {result['I_peak_bank'] / 1e3:.2f} kA, C = {result['C_bank']:.2f} F, V = {result['V_C0']:.2f} V, ESR = {result['R_ESR_bank']:.6f} ohm")


# Plot capacitor voltage and coil current through the rise, flat top and diode freewheel phases
def plot_discharge_phases(result, show=True):
    if result is None:
        print("Couldn't reach target current")
        return

    # Phase 1: capacitor connected, uncontrolled series-RLC current rise.
    t_rise = np.linspace(0, result["t_target"], 1000)
    I_rise = uncontrolled_current(t_rise, result["I_scale"], result["s1"], result["s2"])
    Q_rise = result["I_scale"] * ((np.exp(result["s1"] * t_rise) - 1) / result["s1"] - (np.exp(result["s2"] * t_rise) - 1) / result["s2"])
    V_C_rise = result["V_C0"] - Q_rise / result["C_bank"]

    # Phase 2: PWM regulates I_coil at I_target until V_C reaches V_C_min.
    t_flat = np.linspace(result["t_target"], result["t_flat_end"], 1000)
    V_C_shifted_squared = (result["V_C_target"] - result["V_pwm_offset"]) ** 2 - 2 * result["P_flat_equivalent"] * (t_flat - result["t_target"]) / result["C_bank"]
    V_C_flat = result["V_pwm_offset"] + np.sqrt(np.maximum(V_C_shifted_squared, 0))

    # Phase 3: capacitor isolated; L_coil discharges through R_coil and the diode.
    t_freewheel_elapsed = np.linspace(0, result["t_freewheel"], 1000)
    t_freewheel = result["t_flat_end"] + t_freewheel_elapsed
    I_freewheel = diode_freewheel_current(
        t_freewheel_elapsed,
        result["I_freewheel_0"],
        result["coil"]["R_coil"],
        result["coil"]["L_coil"],
    )
    V_C_freewheel = np.full_like(t_freewheel, result["V_C_disconnect"])

    t_pulse = np.concatenate((t_rise, t_flat[1:], t_freewheel[1:]))
    I_coil = np.concatenate((
        I_rise,
        np.full_like(t_flat[1:], result["coil"]["I_target"]),
        I_freewheel[1:],
    ))
    t_capacitor_connected = np.concatenate((t_rise, t_flat[1:]))
    V_C_connected = np.concatenate((V_C_rise, V_C_flat[1:]))

    figure, current_axis = plt.subplots(figsize=(11, 6))
    voltage_axis = current_axis.twinx()
    current_axis.plot(t_pulse, I_coil / 1e3, label="Coil current")
    voltage_axis.plot(t_capacitor_connected, V_C_connected, color="tab:orange",
                      label="Capacitor voltage (connected)")
    voltage_axis.plot(t_freewheel, V_C_freewheel, color="tab:orange", linestyle="--",
                      label="Capacitor voltage (isolated)")

    # Light phase bands and labels make the switching sequence visible without a schematic.
    phase_spans = (
        (0, result["t_target"], "1: RLC rise", "tab:blue"),
        (result["t_target"], result["t_flat_end"], "2: PWM flat top", "tab:green"),
        (result["t_flat_end"], result["t_current_zero"], "3: Diode freewheel", "tab:red"),
    )
    for t_start, t_end, phase_label, color in phase_spans:
        current_axis.axvspan(t_start, t_end, color=color, alpha=0.07)
        current_axis.text((t_start + t_end) / 2, 0.98, phase_label,
                          transform=current_axis.get_xaxis_transform(),
                          ha="center", va="top", fontsize=9)

    # Timing notation: t1 starts the flat top, t2 ends it, and t_flat = t2 - t1.
    t1 = result["t_target"]
    t2 = result["t_flat_end"]
    current_axis.axvline(t1, color="0.35", linestyle=":")
    current_axis.axvline(t2, color="0.35", linestyle=":")

    # Add a label for T1 and T2 to show t flat top
    current_axis.text(t1, 0.03, f"t1 = {t1:.2f} s", rotation=90,
                      transform=current_axis.get_xaxis_transform(),
                      ha="right", va="bottom", fontsize=9,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    current_axis.text(t2, 0.03, f"t2 = {t2:.2f} s", rotation=90,
                      transform=current_axis.get_xaxis_transform(),
                      ha="right", va="bottom", fontsize=9,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
    current_axis.annotate("", xy=(t2, 0.87), xytext=(t1, 0.87),
                          xycoords=("data", "axes fraction"),
                          arrowprops={"arrowstyle": "<->", "color": "0.25"})
    current_axis.text((t1 + t2) / 2, 0.89, f"t_flat = {result['t_flat']:.2f} s",
                      transform=current_axis.get_xaxis_transform(),
                      ha="center", va="bottom", fontsize=9)

    current_axis.set_title(
        f"Three-phase coil discharge, {result['n_parallel']}p x {result['n_series']}s bank"
    )
    current_axis.set_xlabel("t [s]")
    current_axis.set_ylabel("I_coil [kA]")
    voltage_axis.set_ylabel("V_C [V]")
    current_axis.set_ylim(bottom=0)
    current_axis.grid(True)

    current_handles, current_labels = current_axis.get_legend_handles_labels()
    voltage_handles, voltage_labels = voltage_axis.get_legend_handles_labels()
    current_axis.legend(current_handles + voltage_handles, current_labels + voltage_labels)
    figure.tight_layout()
    if show:
        plt.show()
    return figure


if __name__ == "__main__":
    print("Kenneth's excellent supercapacitor discharger calculator")
    print_copper_cost_summary()
    print_energy_loss_summary()
    #print_turn_copper_results()
    plot_discharge_phases(find_best_bank(optimize_banks(calculate_coil(n_turns=3, copper_added_percent=25), t_flat_target=1.0)))
    #plot_discharge_phases(find_best_bank(optimize_banks(calculate_coil(n_turns=2, copper_added_percent=0), t_flat_target=1.0)))
    #plot_discharge_phases(find_best_bank(optimize_banks(calculate_coil(n_turns=1, copper_added_percent=0), t_flat_target=1.0)))

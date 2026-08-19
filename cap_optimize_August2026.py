"""
Capacitor and coil calculation scratchpad.
Kenneth Petersen
18/08/2026
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

######################################################
# Results, for 0% extra copper:
# for 1 second, 3 turns, 144 modules / 15 cabinets
# For 1/2 field we would need 36 modules /4 cabinets
# For 1/2 time we would need 128 modules / 13 cabinets
######################################################


# What we know / assume

# Capacitor modules to compare. Copy one of these blocks if we get another option
ESR_SAFETY_FACTOR = 2  # Both datasheets say to design with 200% ESR
CAPACITOR_MODULES = (
    {
        "name": "162 V / 92 F",
        "C": 92,
        "V": 162,
        "R_ESR": ESR_SAFETY_FACTOR * 12.2e-3,  # 1 s ESR [ohm]
        "I_peak": 3.15e3,  # [A]
    },
    {
        "name": "102 V / 88 F",
        "C": 88,
        "V": 102,
        "R_ESR": ESR_SAFETY_FACTOR * 7.6e-3,  # 1 s ESR [ohm]
        "I_peak": 2.69e3,  # 1 s peak [A]
    },
)

# Half bridge: FZ3600R17HE4 values at 3600 A
V_CE_sat = 2.45  # Upper IGBT [V]
V_F = 1.95  # Lower antiparallel diode [V]

# Coil requirement and rough geometry
MMF_target = 3.8e6  # [A turns]
n_coils = 16  # All in series
COIL_HEIGHT = 1.43  # [m]
COIL_WIDTH = 1.39  # [m]

CONNECTION_CONDUCTOR_COUNT = 1  # Connections use one turn cross-section for now, idk what we will do irl.
LENGTH_CONNECTION_M = 25  # Everything outside the actual coils [m]
WINDING_STACK_MM = 40  # Total height shared by the busbars [mm]
CONDUCTOR_WIDTH_MM = 100  # Width of one busbar [mm]
INSULATION_MM = 1  # Between turns [mm]
COPPER_RESISTIVITY = 1.71e-8  # Oxygen-free copper at 20 C [ohm m]
COPPER_DENSITY = 8960  # [kg/m^3]

# Easy place to add the joints when we know what they look like
N_SERIES_JOINTS = 0
R_PER_JOINT = 0.0  # [ohm]

# Cost guesses
COPPER_PRICE_EUR_PER_KG = 14.4534  # Raw copper only, finished coils will obviously cost more
MODULES_PER_CABINET = 10
CABINET_COST_EUR = 40_000  # Todo get a better quote from Skeleton

# Known inductance, scale other turn counts with L proportional to N^2
L_ref = 1.6e-3  # [H]
N_ref = 3


# Things to try this time
# -----------------------
T_FLAT_TARGET = 0.5  # [s]
TURNS_TO_TRY = (1, 2, 3)
COPPER_TO_TRY = (0, 10, 25, 50, 80, 100, 150)  # Added conductor width [%]
SERIES_TO_TRY = range(1, 6)
N_PARALLEL_MAX = 1000

# The case I want to see on the plot after the sweep
PLOT_MODULE = "162 V / 92 F"
PLOT_TURNS = 3
PLOT_COPPER = 25


# Work out the coil for one turns/copper case
def calculate_coil(n_turns, copper_added_percent):
    # 40 mm total stack, insulation steals a little and the rest is split between turns
    available_copper_stack_mm = WINDING_STACK_MM - (n_turns - 1) * INSULATION_MM
    copper_thickness_per_turn_mm = available_copper_stack_mm / n_turns

    # For now added copper just means a wider busbar, the 40 mm stack stays the same
    conductor_width_mm = CONDUCTOR_WIDTH_MM * (1 + copper_added_percent / 100)
    A_copper_turn_mm2 = conductor_width_mm * copper_thickness_per_turn_mm
    A_connection_mm2 = A_copper_turn_mm2 * CONNECTION_CONDUCTOR_COUNT

    length_per_turn = 2 * (COIL_HEIGHT + COIL_WIDTH)
    l_winding = n_coils * n_turns * length_per_turn

    R_winding = COPPER_RESISTIVITY * l_winding / (A_copper_turn_mm2 * 1e-6)
    R_connections = COPPER_RESISTIVITY * LENGTH_CONNECTION_M / (A_connection_mm2 * 1e-6)
    R_joints = N_SERIES_JOINTS * R_PER_JOINT
    R_coil = R_winding + R_connections + R_joints

    m_copper_winding_kg = COPPER_DENSITY * l_winding * A_copper_turn_mm2 * 1e-6
    m_copper_connections_kg = COPPER_DENSITY * LENGTH_CONNECTION_M * A_connection_mm2 * 1e-6
    m_copper_kg = m_copper_winding_kg + m_copper_connections_kg

    # MMF = turns * current, shared across all 16 coils
    I_target = MMF_target / (n_coils * n_turns)
    L_coil = L_ref * (n_turns / N_ref) ** 2

    return {
        "n_turns": n_turns,
        "copper_added_percent": copper_added_percent,
        "copper_thickness_per_turn_mm": copper_thickness_per_turn_mm,
        "conductor_width_mm": conductor_width_mm,
        "R_winding": R_winding,
        "R_connections": R_connections,
        "R_joints": R_joints,
        "R_coil": R_coil,
        "L_coil": L_coil,
        "m_copper_kg": m_copper_kg,
        "I_target": I_target,
    }


# One full shot for one bank: uncontrolled rise, PWM flat top, then the low-side diode
def calculate_pulse(n_parallel, n_series, coil, module):
    # Parallel gives current and capacitance, series gives voltage but also more ESR
    n_modules = n_parallel * n_series
    C_bank = module["C"] * n_parallel / n_series
    V_C0 = module["V"] * n_series
    I_peak_bank = module["I_peak"] * n_parallel
    R_ESR_bank = module["R_ESR"] * n_series / n_parallel

    I_target = coil["I_target"]
    L_coil = coil["L_coil"]
    R_total = coil["R_coil"] + R_ESR_bank
    V_drive_0 = V_C0 - V_CE_sat

    # These are not input guards, just banks that cannot make the pulse we want
    if V_drive_0 <= 0 or I_target > I_peak_bank:
        return None

    # Only using the overdamped RLC solution here
    alpha = R_total / (2 * L_coil)
    omega_0 = 1 / np.sqrt(L_coil * C_bank)
    if alpha <= omega_0:
        return None

    beta = np.sqrt(alpha**2 - omega_0**2)
    s1 = -alpha + beta
    s2 = -alpha - beta
    I_scale = V_drive_0 / (2 * L_coil * beta)

    # i(t) during the uncontrolled rise
    def I_rise(t):
        return I_scale * (np.exp(s1 * t) - np.exp(s2 * t))

    # Peak gives brentq a clean upper limit for finding where we first hit setpoint
    t_peak = np.log(s2 / s1) / (s1 - s2)
    I_peak = I_rise(t_peak)
    if I_peak < I_target:
        return None

    t_target = brentq(lambda t: I_rise(t) - I_target, 0, t_peak)

    # Charge taken from the capacitor during the rise, Q = integral i dt
    Q_rise = I_scale * (
        (np.exp(s1 * t_target) - 1) / s1
        - (np.exp(s2 * t_target) - 1) / s2
    )
    V_C_target = V_C0 - Q_rise / C_bank
    E_C0 = 0.5 * C_bank * V_C0**2
    E_rise = 0.5 * C_bank * (V_C0**2 - V_C_target**2)

    # PWM mixes the upper IGBT path and lower diode path to hold I_target
    V_on_path_drop = I_target * R_ESR_bank + V_CE_sat
    V_pwm_offset = V_on_path_drop - V_F
    V_flat_load = I_target * coil["R_coil"] + V_F
    P_flat_equivalent = I_target * V_flat_load

    # At this voltage duty cycle has reached 100%, so the flat top is over
    V_C_min = V_on_path_drop + I_target * coil["R_coil"]
    t_flat = 0.0 if V_C_target <= V_C_min else C_bank * (
        (V_C_target - V_pwm_offset) ** 2 - V_flat_load**2
    ) / (2 * P_flat_equivalent)
    t_flat_end = t_target + t_flat

    # Capacitor is disconnected now, L/R decay plus the diode drop until current is zero
    tau_RL = L_coil / coil["R_coil"]
    t_freewheel = tau_RL * np.log1p(I_target * coil["R_coil"] / V_F)
    t_current_zero = t_flat_end + t_freewheel
    E_L_freewheel_0 = 0.5 * L_coil * I_target**2
    V_C_disconnect = V_C_min if t_flat > 0 else V_C_target

    return {
        "coil": coil,
        "module": module,
        "n_parallel": n_parallel,
        "n_series": n_series,
        "n_modules": n_modules,
        "C_bank": C_bank,
        "V_C0": V_C0,
        "I_peak_bank": I_peak_bank,
        "R_ESR_bank": R_ESR_bank,
        "I_scale": I_scale,
        "s1": s1,
        "s2": s2,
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
        "t_freewheel": t_freewheel,
        "t_current_zero": t_current_zero,
        "E_L_freewheel_0": E_L_freewheel_0,
        "V_C_disconnect": V_C_disconnect,
    }


# Account for where the capacitor energy ends up over the complete pulse
def calculate_energy_losses(pulse):
    coil = pulse["coil"]
    I_target = coil["I_target"]
    s1 = pulse["s1"]
    s2 = pulse["s2"]
    t_target = pulse["t_target"]

    # Current-squared integral during the uncontrolled RLC rise
    integral_I2_rise = pulse["I_scale"]**2 * (
        np.expm1(2 * s1 * t_target) / (2 * s1)
        - 2 * np.expm1((s1 + s2) * t_target) / (s1 + s2)
        + np.expm1(2 * s2 * t_target) / (2 * s2)
    )

    # Charge passes through the upper IGBT during the rise and its PWM on-time
    Q_rise = pulse["C_bank"] * (pulse["V_C0"] - pulse["V_C_target"])
    t_IGBT_on_flat = (
        pulse["C_bank"] * (pulse["V_C_target"] - pulse["V_C_disconnect"])
        / I_target
    )

    # During freewheel the magnetic energy is shared by the coil and diode
    Q_freewheel = (
        I_target * coil["L_coil"] / coil["R_coil"]
        - V_F * pulse["t_freewheel"] / coil["R_coil"]
    )
    E_diode_freewheel = V_F * Q_freewheel

    E_ESR_loss = pulse["R_ESR_bank"] * (
        integral_I2_rise + I_target**2 * t_IGBT_on_flat
    )
    E_IGBT_loss = V_CE_sat * (Q_rise + I_target * t_IGBT_on_flat)
    E_coil_loss = coil["R_coil"] * (
        integral_I2_rise + I_target**2 * pulse["t_flat"]
    )
    E_coil_loss += pulse["E_L_freewheel_0"] - E_diode_freewheel
    E_diode_loss = (
        I_target * V_F * (pulse["t_flat"] - t_IGBT_on_flat)
        + E_diode_freewheel
    )
    E_cap_used = 0.5 * pulse["C_bank"] * (
        pulse["V_C0"]**2 - pulse["V_C_disconnect"]**2
    )

    return {
        "E_cap_used": E_cap_used,
        "E_ESR_loss": E_ESR_loss,
        "E_IGBT_loss": E_IGBT_loss,
        "E_coil_loss": E_coil_loss,
        "E_diode_loss": E_diode_loss,
    }


def print_energy_loss_summary(cases, copper_added_percent=0):
    print(
        f"Energy destinations at +{copper_added_percent}% copper "
        "(% of capacitor energy used)"
    )
    print(
        f"{'Module':>12} | {'Turns':>5} | {'Bank':>11} | {'Used':>10} | "
        f"{'ESR':>7} | {'IGBT':>7} | {'Coil':>7} | {'Diode':>7} | {'Accounted':>9}"
    )
    print("-" * 105)

    for module in CAPACITOR_MODULES:
        for n_turns in TURNS_TO_TRY:
            case = next(
                (
                    case for case in cases
                    if case["module"] is module
                    and case["coil"]["n_turns"] == n_turns
                    and case["coil"]["copper_added_percent"] == copper_added_percent
                ),
                None,
            )
            if case is None or case["pulse"] is None:
                print(f"{module['name']:>12} | {n_turns:>5} | no bank found")
                continue

            pulse = case["pulse"]
            losses = calculate_energy_losses(pulse)
            E_cap_used = losses["E_cap_used"]
            accounted = sum(
                losses[name]
                for name in ("E_ESR_loss", "E_IGBT_loss", "E_coil_loss", "E_diode_loss")
            )

            def percent(name):
                return 100 * losses[name] / E_cap_used

            bank = f"{pulse['n_series']}s x {pulse['n_parallel']}p"
            print(
                f"{module['name']:>12} | {n_turns:>5} | {bank:>11} | "
                f"{E_cap_used / 3.6e6:>7.2f} kWh | "
                f"{percent('E_ESR_loss'):>6.2f}% | "
                f"{percent('E_IGBT_loss'):>6.2f}% | "
                f"{percent('E_coil_loss'):>6.2f}% | "
                f"{percent('E_diode_loss'):>6.2f}% | "
                f"{100 * accounted / E_cap_used:>8.2f}%"
            )
    print()


# Plot the three parts of the pulse for whichever case I am looking at
def plot_pulse(pulse):
    coil = pulse["coil"]

    # 1: capacitor straight onto the coil
    t_rise = np.linspace(0, pulse["t_target"], 1000)
    I_rise = pulse["I_scale"] * (
        np.exp(pulse["s1"] * t_rise) - np.exp(pulse["s2"] * t_rise)
    )
    Q_rise = pulse["I_scale"] * (
        (np.exp(pulse["s1"] * t_rise) - 1) / pulse["s1"]
        - (np.exp(pulse["s2"] * t_rise) - 1) / pulse["s2"]
    )
    V_C_rise = pulse["V_C0"] - Q_rise / pulse["C_bank"]

    # 2: PWM keeps current flat while capacitor voltage falls
    t_flat = np.linspace(pulse["t_target"], pulse["t_flat_end"], 1000)
    V_C_flat = pulse["V_pwm_offset"] + np.sqrt(np.maximum(
        (pulse["V_C_target"] - pulse["V_pwm_offset"]) ** 2
        - 2 * pulse["P_flat_equivalent"] * (t_flat - pulse["t_target"]) / pulse["C_bank"],
        0,
    ))

    # 3: capacitor is out and current freewheels through the diode
    t_diode_elapsed = np.linspace(0, pulse["t_freewheel"], 1000)
    t_diode = pulse["t_flat_end"] + t_diode_elapsed
    I_diode_offset = V_F / coil["R_coil"]
    I_diode = (
        (coil["I_target"] + I_diode_offset)
        * np.exp(-t_diode_elapsed * coil["R_coil"] / coil["L_coil"])
        - I_diode_offset
    )
    I_diode = np.maximum(I_diode, 0)  # Go to zero and stay there

    t_pulse = np.concatenate((t_rise, t_flat[1:], t_diode[1:]))
    I_coil = np.concatenate((
        I_rise,
        np.full_like(t_flat[1:], coil["I_target"]),
        I_diode[1:],
    ))
    t_capacitor = np.concatenate((t_rise, t_flat[1:]))
    V_capacitor = np.concatenate((V_C_rise, V_C_flat[1:]))

    figure, current_axis = plt.subplots(figsize=(11, 6))
    voltage_axis = current_axis.twinx()
    current_axis.plot(t_pulse, I_coil / 1e3, label="Coil current")
    voltage_axis.plot(t_capacitor, V_capacitor, color="tab:orange", label="Capacitor voltage")
    voltage_axis.plot(
        t_diode,
        np.full_like(t_diode, pulse["V_C_disconnect"]),
        color="tab:orange",
        linestyle="--",
        label="Capacitor disconnected",
    )

    t1 = pulse["t_target"]
    t2 = pulse["t_flat_end"]
    current_axis.axvline(t1, color="0.35", linestyle=":")
    current_axis.axvline(t2, color="0.35", linestyle=":")
    current_axis.text(t1, 0.03, f"t1 = {t1:.2f} s", rotation=90,
                      transform=current_axis.get_xaxis_transform(), ha="right", va="bottom")
    current_axis.text(t2, 0.03, f"t2 = {t2:.2f} s", rotation=90,
                      transform=current_axis.get_xaxis_transform(), ha="right", va="bottom")

    current_axis.set_title(
        f"{pulse['module']['name']}: {pulse['n_series']}s x {pulse['n_parallel']}p bank"
    )
    current_axis.set_xlabel("t [s]")
    current_axis.set_ylabel("I coil [kA]")
    voltage_axis.set_ylabel("V capacitor [V]")
    current_axis.set_ylim(bottom=0)
    current_axis.grid(True)

    current_lines, current_labels = current_axis.get_legend_handles_labels()
    voltage_lines, voltage_labels = voltage_axis.get_legend_handles_labels()
    current_axis.legend(current_lines + voltage_lines, current_labels + voltage_labels)
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Do the sweep
    cases = []

    for module in CAPACITOR_MODULES:
        for n_turns in TURNS_TO_TRY:
            for copper_added_percent in COPPER_TO_TRY:
                coil = calculate_coil(n_turns, copper_added_percent) # Generate coil parameters for this configuration
                best_pulse = None
                n_parallel_min = int(np.ceil(coil["I_target"] / module["I_peak"]))

                for n_series in SERIES_TO_TRY:
                    # No point trying parallel counts if series voltage cannot even hold the coil current
                    V_C_min_without_ESR = coil["I_target"] * coil["R_coil"] + V_CE_sat
                    if n_series * module["V"] <= V_C_min_without_ESR:
                        continue

                    # Start at the module current limit and add parallel modules until flat top is long enough
                    for n_parallel in range(n_parallel_min, N_PARALLEL_MAX + 1):
                        pulse = calculate_pulse(n_parallel, n_series, coil, module)
                        if pulse is not None and pulse["t_flat"] >= T_FLAT_TARGET:
                            if best_pulse is None or pulse["n_modules"] < best_pulse["n_modules"]:
                                best_pulse = pulse
                            break

                n_cabinets = (
                    None if best_pulse is None
                    else (best_pulse["n_modules"] + MODULES_PER_CABINET - 1) // MODULES_PER_CABINET
                )
                cost_copper_eur = coil["m_copper_kg"] * COPPER_PRICE_EUR_PER_KG
                cost_cabinets_eur = None if n_cabinets is None else n_cabinets * CABINET_COST_EUR

                cases.append({
                    "module": module,
                    "coil": coil,
                    "pulse": best_pulse,
                    "n_cabinets": n_cabinets,
                    "cost_copper_eur": cost_copper_eur,
                    "cost_cabinets_eur": cost_cabinets_eur,
                    "cost_total_eur": None if cost_cabinets_eur is None else cost_copper_eur + cost_cabinets_eur,
                })


    # Print the useful comparison
    print("Kenneth's excellent supercapacitor discharger calculator")
    print(
        f"Copper {COPPER_PRICE_EUR_PER_KG:.2f} EUR/kg, "
        f"cabinet {CABINET_COST_EUR / 1e3:.0f} kEUR with {MODULES_PER_CABINET} modules\n"
    )

    for module in CAPACITOR_MODULES:
        if(module["name"] == "162 V / 92 F"): # Print only the module we are interested in for now
            print(f"{module['name']} module")

            for n_turns in TURNS_TO_TRY:
                turn_cases = [
                    case for case in cases
                    if case["module"] is module and case["coil"]["n_turns"] == n_turns
                ]
                working_cases = [case for case in turn_cases if case["pulse"] is not None]
                cheapest_case = min(working_cases, key=lambda case: case["cost_total_eur"], default=None)

                print(f"{n_turns} turn(s), target {turn_cases[0]['coil']['I_target'] / 1e3:.1f} kA")
                for case in turn_cases:
                    coil = case["coil"]
                    pulse = case["pulse"]

                    if pulse is None:
                        print(f"  +{coil['copper_added_percent']:>3}% Cu: no bank found")
                        continue

                    marker = "  <-- cheapest" if case is cheapest_case else ""
                    print(
                        f"  +{coil['copper_added_percent']:>3}% Cu: "
                        f"R {coil['R_coil'] * 1e3:>6.3f} mOhm, "
                        f"mass {coil['m_copper_kg'] / 1e3:>5.2f} t, "
                        f"{pulse['n_series']}s x {pulse['n_parallel']}p = {pulse['n_modules']} modules / "
                        f"{case['n_cabinets']} cabinets, "
                        f"copper {case['cost_copper_eur'] / 1e3:>6.1f} kEUR, "
                        f"capacitors {case['cost_cabinets_eur'] / 1e3:>6.1f} kEUR, "
                        f"total {case['cost_total_eur'] / 1e3:>6.1f} kEUR"
                        f"{marker}"
                    )
                print()

    # Short version for comparing the two modules
    print("Best result for each module")
    for n_turns in TURNS_TO_TRY:
        print(f"{n_turns} turn(s)")
        for module in CAPACITOR_MODULES:
            module_cases = [
                case for case in cases
                if case["module"] is module
                and case["coil"]["n_turns"] == n_turns
                and case["pulse"] is not None
            ]
            best_case = min(module_cases, key=lambda case: case["cost_total_eur"])
            pulse = best_case["pulse"]
            print(
                f"  {module['name']}: +{best_case['coil']['copper_added_percent']}% Cu, "
                f"{pulse['n_series']}s x {pulse['n_parallel']}p, "
                f"{best_case['n_cabinets']} cabinets, "
                f"copper {best_case['cost_copper_eur'] / 1e3:.1f} kEUR, "
                f"capacitors {best_case['cost_cabinets_eur'] / 1e3:.1f} kEUR, "
                f"total {best_case['cost_total_eur'] / 1e3:.1f} kEUR"
            )
    print()


    print_energy_loss_summary(cases)
    print_energy_loss_summary(cases, copper_added_percent=100)


    # Plot the case selected near the top
    plot_case = next(
        case for case in cases
        if case["module"]["name"] == PLOT_MODULE
        and case["coil"]["n_turns"] == PLOT_TURNS
        and case["coil"]["copper_added_percent"] == PLOT_COPPER
    )
    #plot_pulse(plot_case["pulse"])

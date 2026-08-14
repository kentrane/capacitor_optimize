"""Calculate a capacitor bank for a coil with a current rise and flat top."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


# Capacitor module
C_MODULE = 92  # Capacitance [F]
V_MODULE = 162  # Voltage [V]
ESR_MODULE = 12.2e-3  # 1 s ESR [ohm]
I_PEAK_MODULE = 3.15e3  # Peak current [A]

# Half bridge: FZ3600R17HE4 values at 3600 A
V_CE_SAT = 2.45  # Upper IGBT voltage drop [V]
V_F = 1.95  # Lower antiparallel-diode voltage drop [V]

# Coil requirement and geometry
MMF_TARGET = 3.8e6  # Required ampere-turns [A turns]
COIL_COUNT = 16  # Coils connected in series
COIL_HEIGHT = 1.43  # Height of one turn [m]
COIL_WIDTH = 1.39  # Width of one turn [m]
WINDING_STACK_MM = 40  # Dimension shared between the turns [mm]
CONDUCTOR_WIDTH_MM = 100  # Width of each turn [mm]
INSULATION_MM = 1  # Insulation between adjacent turns [mm]
COPPER_RESISTIVITY = 1.71e-8  # Oxygen-free copper at 20 C [ohm m]

# Known inductance used to estimate other turn counts with L proportional to N^2
REFERENCE_INDUCTANCE = 1.6e-3  # Inductance at REFERENCE_TURNS [H]
REFERENCE_TURNS = 3


def calculate_coil(turns, copper_added=0):
    """Calculate all electrical coil values from turns, dimensions, and copper area."""
    # The insulation occupies part of the 40 mm winding stack. The remaining stack is split equally between turns.
    available_copper_stack_mm = WINDING_STACK_MM - (turns - 1) * INSULATION_MM
    if available_copper_stack_mm <= 0:
        raise ValueError("There is no room for copper after adding the insulation layers")

    # copper_added changes copper cross-sectional area; it does not add turns or insulation layers.
    base_area_per_turn_mm2 = CONDUCTOR_WIDTH_MM * available_copper_stack_mm / turns
    area_per_turn_mm2 = base_area_per_turn_mm2 * (1 + copper_added / 100)

    # All turns of all coils carry the same current, so their conductor lengths and resistances add in series.
    length_per_turn = 2 * (COIL_HEIGHT + COIL_WIDTH)
    total_length = COIL_COUNT * turns * length_per_turn
    resistance = COPPER_RESISTIVITY * total_length / (area_per_turn_mm2 * 1e-6)

    # MMF = total turns * current. The module count is rounded up to stay within the module current rating.
    target_current = MMF_TARGET / (COIL_COUNT * turns)
    minimum_parallel = int(np.ceil(target_current / I_PEAK_MODULE))
    inductance = REFERENCE_INDUCTANCE * (turns / REFERENCE_TURNS) ** 2

    return {
        "turns": turns,
        "copper_added": copper_added,
        "area_per_turn_mm2": area_per_turn_mm2,
        "total_length": total_length,
        "resistance": resistance,
        "inductance": inductance,
        "target_current": target_current,
        "minimum_parallel": minimum_parallel,
    }


def uncontrolled_current(time, current_scale, s1, s2):
    """Return current during the uncontrolled overdamped RLC rise."""
    return current_scale * (np.exp(s1 * time) - np.exp(s2 * time))


def calculate_discharge(parallel, series, coil):
    """Calculate the uncontrolled rise to target current and the maximum controlled flat top."""
    # Equivalent capacitor bank: parallel adds capacitance/current, while series adds voltage/ESR.
    capacitance = C_MODULE * parallel / series
    initial_voltage = V_MODULE * series
    bank_peak_current = I_PEAK_MODULE * parallel
    bank_esr = ESR_MODULE * series / parallel

    target_current = coil["target_current"]
    inductance = coil["inductance"]
    total_resistance = coil["resistance"] + bank_esr
    drive_voltage = initial_voltage - V_CE_SAT

    if drive_voltage <= 0 or target_current > bank_peak_current: # If we don't have enough voltage or current, we can't reach the target.
        return None

    # For an overdamped series RLC circuit, alpha > omega_0 and the response has two real roots.
    alpha = total_resistance / (2 * inductance)
    omega_0 = 1 / np.sqrt(inductance * capacitance)
    if alpha <= omega_0:
        return None

    beta = np.sqrt(alpha**2 - omega_0**2)
    s1 = -alpha + beta
    s2 = -alpha - beta
    current_scale = drive_voltage / (2 * inductance * beta)

    # find the time when the curent peaks (di/dt = 0) 
    peak_time = np.log(s2 / s1) / (s1 - s2)
    peak_current = uncontrolled_current(peak_time, current_scale, s1, s2)
    if peak_current < target_current: # Couldn't even reach
        return None

    # Use the brentq method to find t1 when the current reaches setpoint
    t1 = brentq(lambda time: uncontrolled_current(time, current_scale, s1, s2) - target_current, 0, peak_time)

    # Charge removed by t1 is the integral of current. Capacitor voltage is U1 = U0 - Q/C.
    charge_to_t1 = current_scale * ((np.exp(s1 * t1) - 1) / s1 - (np.exp(s2 * t1) - 1) / s2)
    voltage_at_t1 = initial_voltage - charge_to_t1 / capacitance

    initial_energy = 0.5 * capacitance * initial_voltage**2
    energy_spent_to_t1 = 0.5 * capacitance * (initial_voltage**2 - voltage_at_t1**2)

    # The flat top ends when the capacitor reaches minimum_voltage and can no longer hold target current.
    bridge_offset = target_current * bank_esr + V_CE_SAT - V_F
    load_voltage = target_current * coil["resistance"] + V_F
    load_power = target_current * load_voltage
    minimum_voltage = bridge_offset + load_voltage
    flat_top_time = 0.0 if voltage_at_t1 <= minimum_voltage else capacitance * ((voltage_at_t1 - bridge_offset) ** 2 - load_voltage**2) / (2 * load_power)
    t2 = t1 + flat_top_time

    return {
        "coil": coil,
        "parallel": parallel,
        "series": series,
        "module_count": parallel * series,
        "capacitance": capacitance,
        "initial_voltage": initial_voltage,
        "bank_peak_current": bank_peak_current,
        "bank_esr": bank_esr,
        "current_scale": current_scale,
        "s1": s1,
        "s2": s2,
        "peak_time": peak_time,
        "peak_current": peak_current,
        "t1": t1,
        "voltage_at_t1": voltage_at_t1,
        "initial_energy": initial_energy,
        "energy_spent_to_t1": energy_spent_to_t1,
        "bridge_offset": bridge_offset,
        "load_power": load_power,
        "minimum_voltage": minimum_voltage,
        "flat_top_time": flat_top_time,
        "t2": t2,
    }


def optimize_banks(coil, target_flat_time=1.0, max_series=6, max_parallel=1000):
    """Find the smallest parallel count for every allowed series count."""
    options = {}
    minimum_voltage = coil["target_current"] * coil["resistance"] + V_CE_SAT

    for series in range(1, max_series + 1):
        options[series] = None
        if series * V_MODULE <= minimum_voltage:
            continue

        for parallel in range(coil["minimum_parallel"], max_parallel + 1):
            result = calculate_discharge(parallel, series, coil)
            if result is not None and result["flat_top_time"] >= target_flat_time:
                options[series] = result
                break

    return options


def find_best_bank(options):
    """Return the feasible option with the lowest total module count."""
    feasible_options = [result for result in options.values() if result is not None]
    return min(feasible_options, key=lambda result: result["module_count"], default=None)


def print_turn_copper_results(turn_counts=(1, 2, 3), copper_percentages=(0, 10, 20, 30, 40, 50), target_flat_time=1.0, max_series=6, max_parallel=1000):
    """Print the cheapest bank for each turn count and copper area."""
    print(f"\nCheapest banks for a {target_flat_time:.2f} s flat top")

    for turns in turn_counts:
        for index, copper_added in enumerate(copper_percentages):
            coil = calculate_coil(turns, copper_added)

            if index == 0:
                print(f"\n{turns} turn(s): target {coil['target_current'] / 1e3:.1f} kA, minimum {coil['minimum_parallel']}p for current")

            best = find_best_bank(optimize_banks(coil, target_flat_time, max_series, max_parallel))
            if best is None:
                print(f"  +{copper_added}% copper: no solution")
            else:
                print(f"  +{copper_added}% copper: R = {coil['resistance'] * 1e3:.3f} mOhm, best/cheapest = {best['series']}s x {best['parallel']}p = {best['module_count']} modules")


def print_bank_options(options, target_flat_time=1.0):
    """Print each series option and identify the bank with the fewest modules."""
    print(f"Banks that provide at least {target_flat_time:.2f} s of flat top:")
    for series, result in options.items():
        if result is None:
            print(f"{series}s: no solution")
        else:
            print(f"{series}s: {result['parallel']}p, {result['module_count']} modules, flat top {result['flat_top_time']:.2f} s")

    best = find_best_bank(options)
    if best is None:
        print("No feasible bank found")
    else:
        print(f"Best/cheapest: {best['parallel']}p x {best['series']}s, {best['module_count']} modules, flat top {best['flat_top_time']:.2f} s")


def print_results(result):
    """Print the main results of one discharge case."""
    if result is None:
        print("Couldn't reach target current")
        return

    coil = result["coil"]
    voltage_remaining = 100 * result["voltage_at_t1"] / result["initial_voltage"]
    energy_spent_percent = 100 * result["energy_spent_to_t1"] / result["initial_energy"]

    print(f"Coil: {coil['turns']} turn(s), +{coil['copper_added']}% copper, R = {coil['resistance'] * 1e3:.3f} mOhm, L = {coil['inductance'] * 1e3:.3f} mH")
    print(f"Target current: {coil['target_current'] / 1e3:.1f} kA")
    print(f"Bank: {result['parallel']}p x {result['series']}s = {result['module_count']} modules")
    print(f"Time to reach target current: {result['t1']:.2f} s")
    print(f"Capacitor voltage at t1: {result['voltage_at_t1']:.2f} V out of {result['initial_voltage']:.2f} V ({voltage_remaining:.2f}% remaining)")
    print(f"Energy spent reaching t1: {result['energy_spent_to_t1'] / 1e6:.2f} MJ out of {result['initial_energy'] / 1e6:.2f} MJ ({energy_spent_percent:.2f}% spent)")
    print(f"Minimum voltage for target current: {result['minimum_voltage']:.2f} V")
    print(f"Maximum flat-top time: {result['flat_top_time']:.2f} s")
    print(f"Flat top ends at t2: {result['t2']:.2f} s")
    print(f"Peak current: {result['peak_current'] / 1e3:.2f} kA ({result['peak_current'] / result['parallel']:.2f} A per module)")
    print(f"Bank rating: {result['bank_peak_current'] / 1e3:.2f} kA, C = {result['capacitance']:.2f} F, V = {result['initial_voltage']:.2f} V, ESR = {result['bank_esr']:.6f} ohm")


def plot_results(result):
    """Plot coil current and capacitor voltage during the rise and flat top."""
    if result is None:
        print("Couldn't reach target current")
        return

    rise_time = np.linspace(0, result["t1"], 1000)
    rise_current = uncontrolled_current(rise_time, result["current_scale"], result["s1"], result["s2"])
    rise_charge = result["current_scale"] * ((np.exp(result["s1"] * rise_time) - 1) / result["s1"] - (np.exp(result["s2"] * rise_time) - 1) / result["s2"])
    rise_voltage = result["initial_voltage"] - rise_charge / result["capacitance"]

    flat_time = np.linspace(result["t1"], result["t2"], 1000)
    voltage_squared = (result["voltage_at_t1"] - result["bridge_offset"]) ** 2 - 2 * result["load_power"] * (flat_time - result["t1"]) / result["capacitance"]
    flat_voltage = result["bridge_offset"] + np.sqrt(np.maximum(voltage_squared, 0))

    pulse_time = np.concatenate((rise_time, flat_time[1:]))
    pulse_current = np.concatenate((rise_current, np.full_like(flat_time[1:], result["coil"]["target_current"])))
    pulse_voltage = np.concatenate((rise_voltage, flat_voltage[1:]))

    figure, current_axis = plt.subplots()
    voltage_axis = current_axis.twinx()
    current_axis.plot(pulse_time, pulse_current / 1e3, label="Coil current")
    voltage_axis.plot(pulse_time, pulse_voltage, color="tab:orange", label="Capacitor voltage")
    current_axis.plot(result["t1"], result["coil"]["target_current"] / 1e3, "ro", label=f"t1 = {result['t1']:.2f} s")
    current_axis.plot(result["t2"], result["coil"]["target_current"] / 1e3, "ko", label=f"t2 = {result['t2']:.2f} s")

    current_axis.set_title(f"LCR with {result['parallel']}p x {result['series']}s: {result['flat_top_time']:.2f} s maximum flat top")
    current_axis.set_xlabel("t [s]")
    current_axis.set_ylabel("Current [kA]")
    voltage_axis.set_ylabel("Capacitor voltage [V]")
    current_axis.grid(True)

    lines = current_axis.get_lines() + voltage_axis.get_lines()
    current_axis.legend(lines, [line.get_label() for line in lines])
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("Kenneth's excellent supercapacitor discharger calculator")
    print_turn_copper_results()
    plot_results(find_best_bank(optimize_banks(calculate_coil(turns=3, copper_added=0), target_flat_time=1.0)))
    plot_results(find_best_bank(optimize_banks(calculate_coil(turns=2, copper_added=0), target_flat_time=1.0)))
    plot_results(find_best_bank(optimize_banks(calculate_coil(turns=1, copper_added=0), target_flat_time=1.0)))

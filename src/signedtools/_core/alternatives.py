# Copied from the SignedTools service by dev/sync_core.py: do not edit here.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Inputs that stand in for each other: a loan's term in years or as a count of payments,
a temperature in °C or °F, an orbit's period or its size.

Small models fill in every field they see. With a pair like years/payments, llama3.2 put the
30 from "a 30-year loan" into payments three times out of three while the description said
"give this or years"; it got it right four times out of four once payments said "leave empty
when years is given" (scripts/ollama_eval/RESULTS.md). So each group below adds that wording
to the tool's input schema (registry.ToolSpec.input_schema): the first choice says
"or give X instead", every other choice says "leave empty when <first> is given".

Each group lists the choices in order, the usual one first. A choice is a field name, or a
tuple of fields given together. Only exclusive choices belong here: a tool that takes "edges
or nodes" but is fine with both is not one. tests/test_alternatives.py checks every name.
"""

import re

ALTERNATIVES: dict[str, tuple[tuple[str | tuple[str, ...], ...], ...]] = {
    "accounting.eoq": (("holding_cost", ("holding_rate", "unit_cost")),),
    "actuarial.credibility": (("k", ("epv", "vhm"), "data"),),
    "ai.markov_chain": (("transition_matrix", "links"),),
    "algo.master_theorem": ((("a", "b"), "terms"),),
    "algo.hash_collision": (("space_bits", "space_size"),),
    "algo.hash_table": (("load_factor", ("items", "slots")),),
    "arch.pipeline": ((("stages", "cycle_time_ns"), "stage_delays_ns"),),
    "astro.julian_date": (("datetime_utc", "jd"),),
    "astro.telescope": (("focal_length_mm", "focal_ratio"),),
    "astro.exoplanet": (("planet_radius_earth", "planet_radius_jupiter"),
                        ("period_days", "semi_major_axis_au")),
    "biology.hardy_weinberg": (("p", "q2", "observed"),),
    "biology.phylogenetic_tree": (("distances", "sequences"),),
    "biology.qpcr": (("log_quantities", "quantities"),),
    "biomech.jump": (("jump_height_cm", "flight_time_s"),),
    "bookkeeping.prepaid_schedule": (("months", "coverage_end"),),
    "business.pricing": (("elasticity", ("prices", "quantities")),
                         ("gross_margin_percent", ("unit_cost", "current_price"))),
    "business.unit_economics": (("monthly_churn_percent", "lifetime_months"),),
    "chemistry.cubic_eos": (("compound", ("critical_temperature", "critical_pressure",
                                          "acentric_factor")),),
    "chemistry.electrolysis": (("substance", "molar_mass_g_per_mol"),),
    "chemistry.equilibrium": (("kp", "kc"),),
    "chemistry.mccabe_thiele": (("relative_volatility", "equilibrium"),
                                ("reflux_ratio", "reflux_factor")),
    "chemistry.reactor": (("conversion", "tau"),),
    "chemistry.solubility": (("solubility_mol_per_l", "solubility_g_per_l"),),
    "chemistry.vapor_pressure": (("temperature", "pressure"),),
    "civil.rational_method": ((("area", "runoff_coefficient"), "subareas"),),
    "civil.scs_runoff": (("curve_number", "subareas"),),
    "clinical.qtc": (("heart_rate", "rr_ms"),),
    "crypto.classical_cipher": (("plaintext", "ciphertext"),),
    "crypto.merkle_tree": (("leaves", "leaf_hashes"),),
    "document.csv_to_excel": (("csv_text", "sheets"),),
    "earth.earthquake": (("magnitude", "seismic_moment_nm", ("rupture_area_km2", "slip_m")),),
    "earth.groundwater": (("hydraulic_gradient", ("head_difference_m", "flow_length_m")),),
    "earth.plate_tectonics": (("elevation_m", "root_depth_m"),),
    "electronics.battery_runtime": (("load_watts", "load_amps"),),
    "electronics.filter_design": (("inductance", "capacitance"),),
    "electronics.pcb_trace_width": (("current", "width_mm"),),
    "encoding.ieee754": (("value", "bits"),),
    "encoding.twos_complement": (("value", "pattern"),),
    "engineering.bolt_torque": (("preload", "proof_strength"),),
    "engineering.gas_dynamics": (("mach", ("known_ratio", "ratio_value")),),
    "engineering.pipe_flow": (("flow_rate", "velocity"),),
    "engineering.voltage_drop": (("awg", "area_mm2"),),
    "finance.capm": (("market_return", "market_premium"),),
    "finance.dcf": (("terminal_growth", "exit_multiple"),),
    "finance.dollar_cost_average": (("amount", "amounts"),),
    "finance.kelly_criterion": ((("win_probability", "win_loss_ratio"),
                                 ("expected_return", "volatility")),),
    "finance.loan_payment": (("years", "payments"),),
    "finance.portfolio": ((("volatilities", "correlations"), "covariance"),),
    "finance.simple_interest": (("years", "days"),),
    "formats.http_status": (("code", "search"),),
    "geo.maidenhead": ((("lat", "lon"), "locator"),),
    "geo.mgrs": ((("lat", "lon"), "mgrs_ref"),),
    "geo.plus_code": ((("lat", "lon"), "code"),),
    "graph.min_cost_flow": (("supplies", ("source", "sink")),),
    "health.bmi": ((("weight_kg", "height_cm"), ("weight_lb", "height_in")),),
    "info.channel_capacity": (("snr_db", "snr_linear"),),
    "info.compression": (("text", "codes"),),
    "info.entropy": (("probabilities", "text"),),
    "info.huffman_code": (("frequencies", "text"),),
    "info.mutual_information": (("joint", ("x", "y")),),
    "legal.frcp_deadline": (("days", "preset"),),
    "legal.table_of_authorities": (("text", "pages"),),
    "list.chunk": (("size", "groups"),),
    "locale.currency_info": (("currency", "territory"),),
    "locale.relative_time": (("seconds", ("start", "end")),),
    "logic.sat_solver": (("clauses", "cnf"),),
    "materials.composite": (("fiber_fraction", "fiber_weight_fraction"),),
    "materials.diffusion": (("diffusion_coefficient", ("d0_m2_per_s",
                                                        "activation_energy_kj_per_mol")),),
    "ml.classification_metrics": ((("y_true", "y_pred"), "cm"),),
    "ml.cross_validation": (("n_samples", "y"),),
    "ml.optimizer_step": (("gradients", "quadratic_curvature"),),
    "network.erlang_b": (("trunks", "target_blocking"),
                         ("traffic_erlangs", ("calls_per_hour", "average_call_minutes"))),
    "network.link_utilization": (("propagation_ms", "rtt_ms"),),
    "network.split": (("new_prefix", "count"),),
    "network.wifi_channel": (("channel", "frequency_mhz"),),
    "optimize.metaheuristic": (("cities", "distances"),),
    "pharm.dosage_calculation": (("rate_ml_per_h", "duration_min"),
                                 ("amount_mg", "amount_meq")),
    "pharm.receptor_binding": (("concentration", "target_occupancy"),),
    "physics.matter_waves": (("position_uncertainty_m", "momentum_uncertainty"),),
    "physics.orbit": (("body", "central_mass_kg"),),
    "physics.pendulum": (("length_m", "period_s"),),
    "physics.radioactive_decay": (("time", "remaining_amount"),),
    "physics.relativity": (("speed_ms", "fraction_of_c"),),
    "physics.rocket": (("exhaust_velocity", "specific_impulse"),),
    "psych.reliability": (("responses", ("item_variances", "total_variance")),
                          ("length_multiple", "target_reliability")),
    "science.resistor_color_code": (("bands", "ohms"),),
    "signal.fir_filter": (("num_taps", "transition_width_hz"),),
    "signal.iir_filter": (("order", "stopband_edge_hz"),),
    "software.cocomo": (("eaf", "effort_multipliers"),),
    "stats.bayes_factor_t": (("n", ("n1", "n2")),),
    "stats.bayes_normal_mean": (("data", ("sample_mean", "n")),),
    "stats.normal_posterior": (("data", ("n", "mean", "sd")),),
    "survey.horizontal_curve": (("radius", "degree_of_curve"),),
    "vision.histogram_threshold": (("image", "histogram"),),
    "vision.pinhole_camera": ((("focal_length_mm", "sensor_width_mm"), "fx_px"),),
    "weather.atmosphere": (("altitude_m", "altitude_ft"), ("pressure_hpa", "pressure_inhg")),
    "weather.comfort_indices": (("temperature_c", "temperature_f"),),
    "weather.convection": (("dew_point_c", "relative_humidity"),),
    "web.sitemap": (("urls", "xml"),),
}


def _say(choice: str | tuple[str, ...]) -> str:
    names = (choice,) if isinstance(choice, str) else choice
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _fields(choice: str | tuple[str, ...]) -> tuple[str, ...]:
    return (choice,) if isinstance(choice, str) else choice


def notes(tool: str) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Field -> (the sentence to add to its description, the fields that sentence names)."""
    out: dict[str, tuple[str, tuple[str, ...]]] = {}
    for group in ALTERNATIVES.get(tool, ()):
        first, others = group[0], group[1:]
        verb = "is" if isinstance(first, str) else "are"
        named = tuple(f for c in others for f in _fields(c))
        for f in _fields(first):
            rest = (_say(others[0]) if len(others) == 1
                    else ", or ".join(_say(c) for c in others) + ",")
            out[f] = (f"Or give {rest} instead.", named)
        for c in others:
            for f in _fields(c):
                out[f] = (f"Leave empty when {_say(first)} {verb} given.", _fields(first))
    return out


def annotate(tool: str, schema: dict) -> dict:
    """The input schema with each alternative field's description saying what it stands in
    for. A description that already names the other field is left as it is."""
    props = schema.get("properties", {})
    for field, (sentence, named) in notes(tool).items():
        prop = props.get(field)
        if prop is None:
            continue
        desc = prop.get("description", "")
        if any(re.search(rf"\b{re.escape(n)}\b", desc) for n in named):
            continue
        desc = desc.rstrip()
        if desc and not desc.endswith((".", "!", "?")):
            desc += "."
        prop["description"] = f"{desc} {sentence}" if desc else sentence
    return schema


def clash(tool: str, given: set[str]) -> str:
    """When a call filled in more than one choice of a group, the sentence that says so, to
    add to the tool's error (a model told only "give A or B" tends to resend both)."""
    for group in ALTERNATIVES.get(tool, ()):
        hit = [tuple(f for f in _fields(c) if f in given) for c in group]
        hit = [h for h in hit if h]
        if len(hit) >= 2:
            names = " and ".join(_say(h) for h in hit)
            return f"You gave {names}, which stand in for each other: give only one of them."
    return ""

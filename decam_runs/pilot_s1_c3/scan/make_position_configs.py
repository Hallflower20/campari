"""Write the fit configs of the position scan: the packaged DECam config with other photometry.campari.decam.position.

    python make_position_configs.py [--config <decam_config.yaml>] [--check]

Run it again after any change of the packaged config, so that the position settings stay the only difference. --check
writes nothing and fails if the settings in the files here are not those it would write, whatever the comments (the scan
jobs run it with the config of their code snapshot).
"""

import argparse
import pathlib
import re
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
PACKAGED = HERE.parents[2] / "campari" / "decam" / "decam_config.yaml"

VARIANTS = {
    # The S/N limit is tested after the fit, not at the input position.
    "gate": {"gate_after_fit": "true"},
    # As well: positions up to 3.5 px from the input are accepted.
    "wide": {"gate_after_fit": "true", "max_offset_px": "3.5"},
    # As well: epochs count by the light their neighbours in time show.
    "new": {"gate_after_fit": "true", "max_offset_px": "3.5", "light_curve_days": "20.0"},
    # As well: a lower S/N limit, which the weights make affordable.
    "snr12": {"gate_after_fit": "true", "max_offset_px": "3.5", "light_curve_days": "20.0", "min_total_snr": "12.0"},
    # As well: more steps, which the two passes of the weighted fit can need. The proposed settings, also written to
    # ../position_2.yaml, for fit_batch --config.
    "final": {"gate_after_fit": "true", "max_offset_px": "3.5", "light_curve_days": "20.0", "min_total_snr": "12.0",
              "max_iterations": "40"},
    # "new" with the S/N and uncertainty limits off, to measure what those limits protect from.
    "forced": {"gate_after_fit": "true", "max_offset_px": "3.5", "light_curve_days": "20.0", "min_total_snr": "0.0",
               "max_sigma_px": "99.0"},
}
PROPOSED = "final"


def variant(text, name, settings):
    """The config text with the position settings replaced or added."""
    lines = text.splitlines()
    start = next(k for k, line in enumerate(lines) if re.fullmatch(r"\s+position:\s*", line))
    indent = " " * (len(lines[start]) - len(lines[start].lstrip()) + 2)
    end = start + 1
    while lines[end].startswith(indent):
        end += 1
    block = [line for line in lines[start + 1:end]
             if line.strip().split(":")[0] not in settings]
    block += [f"{indent}{key}: {value}" for key, value in settings.items()]
    head = [f"# Position scan, variant {name}: campari/decam/decam_config.yaml with other position settings.",
            "# Written by make_position_configs.py. Do not edit."]
    return "\n".join(head + lines[:start + 1] + block + lines[end:]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=pathlib.Path, default=PACKAGED)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text, stale = args.config.read_text(), []
    for name, settings in VARIANTS.items():
        wanted = variant(text, name, settings)
        for path in [HERE / f"config_position_{name}.yaml"] + [HERE.parent / "position_2.yaml"] * (name == PROPOSED):
            if not args.check:
                path.write_text(wanted)
            elif not path.exists() or yaml.safe_load(path.read_text()) != yaml.safe_load(wanted):
                stale.append(path.name)
    if stale:
        print(f"not made from {args.config}: {stale}. Run {pathlib.Path(__file__).name} and commit.", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

UNIT_SCALES = {
    "voltage": {"V": 1.0, "mV": 1e-3},
    "current": {"A": 1.0, "mA": 1e-3, "uA": 1e-6, "nA": 1e-9, "pA": 1e-12, "fA": 1e-15},
    # Target for power_uw is uW
    "power": {"W": 1e6, "mW": 1e3, "uW": 1.0, "nW": 1e-3, "pW": 1e-6},
    "time": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9},
    "freq": {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6},
}

# Target for noise_a_per_rthz is A / sqrt(Hz); tuple = (scale, is_squared_psd)
NOISE_UNITS = {
    "A/rtHz": (1.0, False),
    "mA/rtHz": (1e-3, False),
    "uA/rtHz": (1e-6, False),
    "nA/rtHz": (1e-9, False),
    "pA/rtHz": (1e-12, False),
    "fA/rtHz": (1e-15, False),
    "A^2/Hz": (1.0, True),
    "mA^2/Hz": (1e-3, True),
    "uA^2/Hz": (1e-6, True),
    "nA^2/Hz": (1e-9, True),
    "pA^2/Hz": (1e-12, True),
    "fA^2/Hz": (1e-15, True),
}

DEFAULT_UNITS = {
    "voltage": "V",
    "current": "A",
    "power": "uW",
    "time": "s",
    "freq": "Hz",
    "noise": "A/rtHz",
}


def norm_micro(text):
    return str(text).replace("µ", "u").replace("μ", "u").strip()


def clean_dragged_path(raw):
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1]
    else:
        s = s.replace("\\ ", " ")
    return Path(s).expanduser()


def read_text_auto(path):
    data = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def is_number(cell):
    s = cell.strip()
    if not s:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


def numeric_fraction(row):
    non_empty = [c.strip() for c in row if c.strip() != ""]
    if not non_empty:
        return 0.0
    return sum(is_number(c) for c in non_empty) / len(non_empty)


def detect_delimiter(lines):
    sample = [ln for ln in lines[-20:] if ln.strip()]
    if not sample:
        sample = lines[:20]
    counts = {d: sum(ln.count(d) for ln in sample) for d in (",", "\t", ";")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def make_unique_headers(cols):
    seen = {}
    out = []
    for idx, c in enumerate(cols):
        base = norm_micro(c) or f"col_{idx}"
        if base not in seen:
            seen[base] = 1
            out.append(base)
        else:
            seen[base] += 1
            out.append(f"{base}_{seen[base]}")
    return out


def parse_easyexpert_table(rows):
    header = None
    data_rows = []
    for row in rows:
        if not row:
            continue
        tag = row[0].strip().lower()
        if tag == "dataname" and header is None:
            header = [c.strip() for c in row[1:]]
        elif tag == "datavalue" and header is not None:
            vals = [c.strip() for c in row[1:]]
            if len(vals) < len(header):
                vals += [""] * (len(header) - len(vals))
            data_rows.append(vals[: len(header)])
    if not header or not data_rows:
        return None
    while header and header[-1] == "" and all(r[-1] == "" for r in data_rows):
        header.pop()
        for r in data_rows:
            r.pop()
    return pd.DataFrame(data_rows, columns=make_unique_headers(header))


def looks_like_unit_row(row):
    non_empty = [norm_micro(c) for c in row if c.strip() != ""]
    if not non_empty or numeric_fraction(row) >= 0.5:
        return False
    hits = 0
    pat = re.compile(r"^[\(\[]?[a-zA-Z0-9\^\/\*\s\-]+[\)\]]?$")
    for c in non_empty:
        if len(c) <= 14 and pat.match(c):
            hits += 1
    return hits / len(non_empty) >= 0.7


def extract_raw_table(text):
    lines = [ln for ln in text.splitlines() if ln.strip() != ""]
    if not lines:
        raise ValueError("Input file is empty.")

    delim = detect_delimiter(lines)
    rows = list(csv.reader(lines, delimiter=delim))

    # 1. Keysight B1500A EasyEXPERT (or Keithley KITE DataName/DataValue format)
    ee_df = parse_easyexpert_table(rows)
    if ee_df is not None:
        return ee_df, delim, "DataName/DataValue"

    # 2. Generic CSV/TSV with optional metadata preamble (+ optional units row)
    header_idx = None
    data_idx = None
    merge_units = False
    for i in range(len(rows) - 1):
        row = rows[i]
        non_empty = [c for c in row if c.strip() != ""]
        if len(non_empty) < 2 or numeric_fraction(row) >= 0.5:
            continue
        r1 = rows[i + 1]
        if len([c for c in r1 if c.strip() != ""]) >= 2 and numeric_fraction(r1) >= 0.7:
            header_idx = i
            data_idx = i + 1
            break
        if i + 2 < len(rows) and looks_like_unit_row(r1):
            r2 = rows[i + 2]
            if len([c for c in r2 if c.strip() != ""]) >= 2 and numeric_fraction(r2) >= 0.7:
                header_idx = i
                data_idx = i + 2
                merge_units = True
                break

    if header_idx is None:
        raise ValueError("Could not find a table header followed by numeric rows.")

    header = [c.strip() for c in rows[header_idx]]
    if merge_units:
        units = [c.strip() for c in rows[header_idx + 1]]
        combined = []
        for idx, h in enumerate(header):
            u = units[idx] if idx < len(units) else ""
            if u and not (u.startswith("(") or u.startswith("[")):
                u = f"({u})"
            combined.append(f"{h} {u}".strip() if h else u)
        header = combined

    data_rows = []
    width = len(header)
    for row in rows[data_idx:]:
        if len([c for c in row if c.strip() != ""]) < 2 or numeric_fraction(row) < 0.5:
            continue
        vals = [c.strip() for c in row]
        if len(vals) < width:
            vals += [""] * (width - len(vals))
        data_rows.append(vals[:width])

    while header and header[-1] == "" and all(r[-1] == "" for r in data_rows):
        header.pop()
        for r in data_rows:
            r.pop()

    if not data_rows:
        raise ValueError("No numeric data rows found after header.")
    return pd.DataFrame(data_rows, columns=make_unique_headers(header)), delim, "table"


def _unit_chunks(col_name):
    s = norm_micro(col_name)
    chunks = re.findall(r"[\(\[]([^\)\]]+)[\)\]]", s)
    tail_parts = re.split(r"[_\s/]+", s)
    if tail_parts:
        chunks.append(tail_parts[-1])
    return [c.strip() for c in chunks if c.strip()]


def detect_unit(col_name, kind):
    s = norm_micro(col_name)
    if kind == "noise":
        for chunk in _unit_chunks(s) + [s]:
            m_psd = re.search(
                r"\b(f|p|n|u|m)?a\s*(?:\^|\*\*)?\s*2\s*/\s*hz\b", chunk, flags=re.IGNORECASE
            )
            if m_psd:
                pfx = (m_psd.group(1) or "").lower()
                return f"{pfx}A^2/Hz"
            m_amp = re.search(
                r"\b(f|p|n|u|m)?a\s*/\s*(?:sqrt\s*\(\s*hz\s*\)|rt\s*hz|hz\s*(?:\^|\*\*)?\s*0\.5)",
                chunk,
                flags=re.IGNORECASE,
            )
            if m_amp:
                pfx = (m_amp.group(1) or "").lower()
                return f"{pfx}A/rtHz"
        return "A/rtHz"

    table = UNIT_SCALES[kind]
    for chunk in _unit_chunks(s):
        if kind == "freq":
            if chunk == "MHz":
                return "MHz"
            if chunk.lower() == "khz":
                return "kHz"
            if chunk.lower() == "hz":
                return "Hz"
        else:
            for u in table:
                if chunk.lower() == u.lower():
                    return u
    return DEFAULT_UNITS[kind]


def apply_unit(arr, unit, kind):
    if kind == "noise":
        scale, is_psd = NOISE_UNITS[unit]
        vals = np.maximum(arr, 0.0)
        return np.sqrt(vals) * scale if is_psd else vals * scale
    return arr * UNIT_SCALES[kind][unit]


def _col_base(col_name):
    s = re.sub(r"[\(\[][^\)\]]*[\)\]]", "", norm_micro(col_name)).lower()
    s = re.sub(r"[^a-z0-9]", "", s)
    return s


def guess_col(columns, exact_list, contains_list, exclude_list=()):
    bases = [_col_base(c) for c in columns]
    for target in exact_list:
        for i, b in enumerate(bases):
            if b == target and not any(ex in b for ex in exclude_list):
                return i
    for sub in contains_list:
        for i, b in enumerate(bases):
            if sub in b and not any(ex in b for ex in exclude_list):
                return i
    return None


def resolve_col_arg(arg, columns):
    if arg is None:
        return None
    s = str(arg).strip()
    if s.isdigit() and 0 <= int(s) < len(columns):
        return int(s)
    for i, c in enumerate(columns):
        if c == s or norm_micro(c).lower() == norm_micro(s).lower():
            return i
    raise ValueError(f"Column '{arg}' not found. Available: {list(columns)}")


def _dedup_sort(x, y):
    tmp = pd.DataFrame({"x": x, "y": y}).groupby("x", as_index=False)["y"].mean()
    tmp = tmp.sort_values("x")
    return tmp["x"].to_numpy(dtype=float), tmp["y"].to_numpy(dtype=float)


def split_dual_sweep(x, y):
    dv = np.diff(x)
    nz_idx = np.where(np.abs(dv) > 1e-12)[0]
    if len(nz_idx) < 2:
        xf, yf = _dedup_sort(x, y)
        return xf, yf, None, "single monotonic sweep"

    signs = np.sign(dv[nz_idx])
    flips = np.where(signs[1:] != signs[:-1])[0]
    if len(flips) == 0:
        xf, yf = _dedup_sort(x, y)
        return xf, yf, None, "single monotonic sweep"

    bounds = [0] + [int(nz_idx[f + 1]) for f in flips] + [len(x) - 1]
    segs = []
    for k in range(len(bounds) - 1):
        xs = x[bounds[k] : bounds[k + 1] + 1]
        ys = y[bounds[k] : bounds[k + 1] + 1]
        d_sign = 1 if (xs[-1] - xs[0]) >= 0 else -1
        segs.append((xs, ys, d_sign))

    if len(segs) == 2:
        s0, s1 = segs
        fwd_raw = s0 if s0[2] >= 0 else s1
        rev_raw = s1 if s0[2] >= 0 else s0
        note = "split 2-leg dual sweep"
    elif len(segs) == 3 and segs[0][2] == segs[2][2] and segs[0][2] != segs[1][2]:
        # Closed loop e.g. 0 -> +V -> -V -> 0
        stitched_x = np.concatenate([segs[2][0], segs[0][0]])
        stitched_y = np.concatenate([segs[2][1], segs[0][1]])
        stitched = (stitched_x, stitched_y, segs[0][2])
        other = segs[1]
        fwd_raw = stitched if stitched[2] >= 0 else other
        rev_raw = other if stitched[2] >= 0 else stitched
        note = "stitched closed-loop 3-leg sweep into full forward/reverse branches"
    else:
        ranked = sorted(segs, key=lambda s: len(s[0]), reverse=True)[:2]
        fwd_raw = ranked[0] if ranked[0][2] >= 0 else ranked[1]
        rev_raw = ranked[1] if ranked[0][2] >= 0 else ranked[0]
        note = f"WARNING: {len(segs)} sweep legs detected; kept the 2 longest legs"

    xf, yf = _dedup_sort(fwd_raw[0], fwd_raw[1])
    xr, yr = _dedup_sort(rev_raw[0], rev_raw[1])
    yr_interp = np.interp(xf, xr, yr, left=np.nan, right=np.nan)
    return xf, yf, yr_interp, note


def prompt_col(label, columns, default_idx):
    print(f"\nColumns:")
    for i, c in enumerate(columns):
        mark = "  <- suggested" if i == default_idx else ""
        print(f"  [{i}] {c}{mark}")
    default_str = str(default_idx) if default_idx is not None else "0"
    raw = input(f"Select {label} index [{default_str}]: ").strip()
    return int(raw) if raw != "" else int(default_str)


def prompt_unit(label, kind, detected):
    valid = list(NOISE_UNITS.keys()) if kind == "noise" else list(UNIT_SCALES[kind].keys())
    raw = input(f"Unit for {label} ({'/'.join(valid)}) [{detected}]: ").strip()
    if raw == "":
        return detected
    for u in valid:
        if raw.lower() == u.lower():
            return u
    raise ValueError(f"Unsupported unit '{raw}'. Choose from: {', '.join(valid)}")


def mode_spec(mode):
    return {
        "power": ("power_uw", "power", "iph_a", "current", None, "power_iph"),
        "noise": ("freq_hz", "freq", "noise_a_per_rthz", "noise", None, "noise_psd"),
        "iv": ("voltage_v", "voltage", "i_forward_a", "current", "i_reverse_a", "dual_sweep_iv"),
        "transient": ("time_s", "time", "current_a", "current", None, "transient_pulse"),
        "fet": ("vg_v", "voltage", "id_a", "current", "id_rev_a", "fet_transfer"),
    }[mode]


def suggest_indices(mode, columns):
    if mode == "power":
        xi = guess_col(columns, ["power", "p", "popt", "pin"], ["power", "irrad", "optical"])
        yi = guess_col(columns, ["iph", "current", "i", "id", "draini"], ["iph", "photo", "current"])
        return xi, yi, None
    if mode == "noise":
        xi = guess_col(columns, ["freq", "frequency", "f"], ["freq"])
        yi = guess_col(columns, ["noise", "psd", "in", "sn"], ["noise", "psd", "spectral", "density"])
        return xi, yi, None
    if mode == "iv":
        xi = guess_col(
            columns,
            ["voltage", "v", "vd", "vds", "vbias", "bias", "anodev", "drainv", "smu1v"],
            ["volt", "bias", "anodev", "drainv"],
            exclude_list=("gate", "vg"),
        )
        yi = guess_col(
            columns,
            ["iforward", "ifwd", "current", "i", "id", "ids", "anodei", "draini", "smu1i"],
            ["fwd", "forw", "curr", "anodei", "draini", "ids"],
            exclude_list=("gate", "ig", "rev", "back"),
        )
        y2i = guess_col(columns, ["ireverse", "irev"], ["rev", "back"], exclude_list=("gate", "vg"))
        return xi, yi, y2i
    if mode == "transient":
        xi = guess_col(columns, ["time", "t", "elapsed"], ["time"])
        yi = guess_col(columns, ["current", "i", "id", "iph"], ["curr", "iph"], exclude_list=("gate", "ig"))
        return xi, yi, None
    # fet
    xi = guess_col(columns, ["vg", "vgs", "gatev", "vgate", "gate"], ["gatev", "vgate", "vgs", "vg"])
    yi = guess_col(
        columns,
        ["id", "ids", "draini", "idrain", "current", "i"],
        ["draini", "idrain", "ids", "curr"],
        exclude_list=("gate", "ig", "rev", "back"),
    )
    y2i = guess_col(columns, ["idrev", "irev"], ["rev", "back"], exclude_list=("gate", "vg"))
    return xi, yi, y2i


def convert_file(
    input_path,
    mode,
    output_path=None,
    x_col=None,
    y_col=None,
    y2_col=None,
    x_unit=None,
    y_unit=None,
    no_split=False,
    subtract_dark=0.0,
    interactive=False,
):
    text = read_text_auto(input_path)
    df_raw, delim, fmt_tag = extract_raw_table(text)
    cols = list(df_raw.columns)
    x_out_name, x_kind, y_out_name, y_kind, y2_out_name, suffix = mode_spec(mode)

    delim_name = {"," : "comma", "\t": "tab", ";": "semicolon"}.get(delim, delim)
    print(f"Detected format: {fmt_tag} ({delim_name}-delimited), {len(df_raw)} rows, {len(cols)} cols")

    sx, sy, sy2 = suggest_indices(mode, cols)
    xi = resolve_col_arg(x_col, cols) if x_col is not None else sx
    yi = resolve_col_arg(y_col, cols) if y_col is not None else sy
    y2i = resolve_col_arg(y2_col, cols) if y2_col is not None else sy2

    if interactive:
        xi = prompt_col(x_out_name, cols, xi)
        yi = prompt_col(y_out_name, cols, yi)
        if y2_out_name:
            raw_y2 = input(
                f"Optional {y2_out_name} column index (blank to auto-split stacked sweep) "
                f"[{'' if y2i is None else y2i}]: "
            ).strip()
            if raw_y2 != "":
                y2i = int(raw_y2)
            elif y2i is not None:
                pass
        xu = prompt_unit(cols[xi], x_kind, x_unit or detect_unit(cols[xi], x_kind))
        yu = prompt_unit(cols[yi], y_kind, y_unit or detect_unit(cols[yi], y_kind))
        if mode == "power" and subtract_dark == 0.0:
            raw_dk = input("Optional dark current to subtract (in A, e.g. 4e-13) [0]: ").strip()
            if raw_dk:
                subtract_dark = float(raw_dk)
    else:
        if xi is None or yi is None:
            raise ValueError(
                f"Could not auto-detect x/y columns for mode '{mode}'. "
                f"Pass --x-col and --y-col. Available: {cols}"
            )
        xu = x_unit or detect_unit(cols[xi], x_kind)
        yu = y_unit or detect_unit(cols[yi], y_kind)

    x_num = pd.to_numeric(df_raw.iloc[:, xi], errors="coerce").to_numpy(dtype=float)
    y_num = pd.to_numeric(df_raw.iloc[:, yi], errors="coerce").to_numpy(dtype=float)
    if y2i is not None:
        y2_num = pd.to_numeric(df_raw.iloc[:, y2i], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(x_num) & np.isfinite(y_num)
        x_vals = apply_unit(x_num[mask], xu, x_kind)
        y_vals = apply_unit(y_num[mask], yu, y_kind)
        y2_vals = apply_unit(y2_num[mask], yu, y_kind)
        out_df = pd.DataFrame({x_out_name: x_vals, y_out_name: y_vals, y2_out_name: y2_vals})
        if mode == "iv":
            out_df = out_df.dropna(subset=[x_out_name, y_out_name, y2_out_name])
        sweep_note = f"paired columns ({cols[yi]} / {cols[y2i]})"
    else:
        mask = np.isfinite(x_num) & np.isfinite(y_num)
        x_vals = apply_unit(x_num[mask], xu, x_kind)
        y_vals = apply_unit(y_num[mask], yu, y_kind)
        if mode == "power" and subtract_dark != 0.0:
            y_vals = y_vals - subtract_dark

        if mode in ("iv", "fet") and not no_split:
            xf, yf, yr, sweep_note = split_dual_sweep(x_vals, y_vals)
            if yr is not None:
                out_df = pd.DataFrame({x_out_name: xf, y_out_name: yf, y2_out_name: yr})
                if mode == "iv":
                    out_df = out_df.dropna(subset=[x_out_name, y_out_name, y2_out_name])
            else:
                if mode == "iv":
                    raise ValueError(
                        "Single monotonic I-V sweep detected; Tab 2 in app.py requires both "
                        "forward and reverse columns (voltage_v, i_forward_a, i_reverse_a)."
                    )
                out_df = pd.DataFrame({x_out_name: xf, y_out_name: yf})
        else:
            out_df = pd.DataFrame({x_out_name: x_vals, y_out_name: y_vals})
            sweep_note = "direct column conversion"

    if out_df.empty:
        raise ValueError("Converted table has 0 valid rows.")

    out_path = Path(output_path) if output_path else Path(input_path).with_name(
        f"{Path(input_path).stem}_{suffix}.csv"
    )
    out_df.to_csv(out_path, index=False, float_format="%.6e")
    print(f"Saved: {out_path} ({len(out_df)} rows) | cols={list(out_df.columns)}")
    print(f"Units applied: {cols[xi]} [{xu}] -> {x_out_name} | {cols[yi]} [{yu}] -> {y_out_name}")
    print(f"Sweep handling: {sweep_note}")
    return out_path, out_df


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw Keithley/Keysight/lab exports into app.py CSV format."
    )
    parser.add_argument("input", nargs="?", help="Path to raw CSV/TSV/TXT file")
    parser.add_argument("--mode", choices=["power", "noise", "iv", "transient", "fet"])
    parser.add_argument("--out", help="Output CSV path")
    parser.add_argument("--x-col", help="X column name or 0-based index")
    parser.add_argument("--y-col", help="Y column name or 0-based index")
    parser.add_argument("--y2-col", help="Optional reverse-sweep Y column name or index")
    parser.add_argument("--x-unit", help="Override detected X unit (e.g., mW, ms, kHz, mV)")
    parser.add_argument("--y-unit", help="Override detected Y unit (e.g., nA, pA, pA/rtHz, pA^2/Hz)")
    parser.add_argument("--no-split", action="store_true", help="Do not auto-split stacked sweeps")
    parser.add_argument("--subtract-dark", type=float, default=0.0, help="Dark current (A) for power mode")
    args = parser.parse_args()

    interactive = args.input is None or args.mode is None
    if interactive:
        in_path = clean_dragged_path(args.input or input("Drag & drop raw CSV/TXT file here (then Enter): "))
        mode = args.mode
        while mode not in ("power", "noise", "iv", "transient", "fet"):
            mode = input("Mode (power / noise / iv / transient / fet): ").strip().lower()
    else:
        in_path = clean_dragged_path(args.input)
        mode = args.mode

    if not in_path.exists():
        raise SystemExit(f"File not found: {in_path}")

    convert_file(
        in_path,
        mode=mode,
        output_path=args.out,
        x_col=args.x_col,
        y_col=args.y_col,
        y2_col=args.y2_col,
        x_unit=args.x_unit,
        y_unit=args.y_unit,
        no_split=args.no_split,
        subtract_dark=args.subtract_dark,
        interactive=interactive,
    )


if __name__ == "__main__":
    main()
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="CCPS/MoS2 Photodetector & 2D-FET Auditor",
    layout="wide",
)

# Physical constants (SI)
H = 6.62607015e-34
C = 2.99792458e8
Q = 1.602176634e-19

# Published CCPS (CuCrP2S6) reference Raman modes (cm^-1)
RAMAN_REFS = [
    ("R(PS3)", 204.0),
    ("T(PS3)", 266.0),
    ("Out-of-plane P-P", 378.0),
    ("P-S stretch", 591.0),
]

LANG_NAMES = {
    "en": "English",
    "zh-TW": "繁體中文",
    "zh-CN": "简体中文",
}

TEXT = {
    "en": {
        "app_title": "CCPS/MoS2 Photodetector & 2D-FET Auditor (v0.3)",
        "app_caption": "100% local processing — your raw FYP CSV files never leave your computer.",
        "sb_header": "Device Metadata",
        "device_id": "Device ID / sample name",
        "area_um2": "Active area A (um^2)",
        "wavelength_nm": "Wavelength (nm)",
        "i_dark_a": "Dark current I_dark (A)",
        "op_freq_hz": "Target modulation freq f (Hz)",
        "power_mode_header": "Optical Power Input Mode",
        "power_mode_label": "CSV `power_uw` represents:",
        "power_direct": "Power on active area (uW)",
        "power_spot": "Total beam power (uW) + spot diameter",
        "spot_diam": "Circular beam spot diameter (um)",
        "sweep_rate": "I-V sweep rate (V/s, 0 if unrecorded)",
        "electrode_notes": "Contacts / polar axis notes",
        "benchmarks_caption": (
            "Benchmarks: Pecunia et al., Nat. Photonics 19(11), 1178-1188 (Nov 2025); "
            "Kim et al., ACS Nano 19(41), 36614-36625 (Oct 2025); "
            "Deng et al., ACS Photonics 13(7), 1752-1756 (Apr 2026)."
        ),
        "tab1": "1. Power, EQE & Noise / D*",
        "tab2": "2. Dual-Sweep I-V (Cu+ Hysteresis)",
        "tab3": "3. Transient Pulse (10-90% Edges)",
        "tab4": "4. 2D-FET Mobility & CCPS Raman",
        "pwr_upload": "Upload Iph vs Power CSV (power_uw, iph_a)",
        "dl_demo_pwr": "Download Demo Power CSV",
        "noise_upload": "Optional: Noise PSD CSV (freq_hz, noise_a_per_rthz)",
        "dl_demo_noise": "Download Demo Noise CSV",
        "demo_pwr_info": "Showing built-in CCPS/MoS2 demo data (sublinear alpha ~ 0.62 and 1/f noise){suffix}.",
        "demo_pwr_spot_suffix": " (interpreted as total beam power using sidebar spot diameter)",
        "spot_overfilled": "Overfilled spot: A_spot={a_spot:.1f} um^2, overlap={ov:.3f}, median P_D={pd_med:.2e} W/cm^2",
        "spot_underfilled": "Underfilled spot: A_spot={a_spot:.1f} um^2 < A_dev={a_dev:.1f} um^2; using A_spot for D*",
        "tophat_suffix": " (uniform top-hat approximation).",
        "mode_direct_val": "Direct on active area",
        "mode_direct_note": "A={a_um2:.1f} um^2",
        "m_alpha": "Exponent alpha",
        "m_r": "Median R (A/W)",
        "m_eqe": "EQE at median R",
        "m_dstar_shot": "Shot-noise D* (Jones)",
        "no_noise_title": "Upload Noise PSD CSV\nto audit D*",
        "sum_overlap": "Beam spot overlap",
        "sum_mode": "Power input mode",
        "sum_alpha": "Power-law exponent alpha",
        "sum_alpha_note": "Iph ~ P^alpha",
        "sum_r": "Median Responsivity R",
        "sum_r_note": "At {wl:.0f} nm",
        "sum_eqe": "EQE (at median R)",
        "sum_eqe_note": "Gain if >100%",
        "sum_dstar_shot": "Shot-noise D*",
        "sum_dstar_shot_note": "I_dark={idark:.2e} A",
        "sum_dstar_meas": "Measured D* (at f)",
        "sum_dstar_meas_note": "Log-log interp at {f:.2f} Hz",
        "sum_ratio": "D*_shot / D*_meas ratio",
        "sum_ratio_note": "PSD slope gamma={gamma:.2f}",
        "sec_spot": "Underfilled Beam Spot",
        "msg_spot_under": "Spot area ({a_spot:.1f} um^2) is smaller than active area ({a_dev:.1f} um^2). Using illuminated spot area for D* and power density.",
        "sec_noise_freq": "Noise Frequency Range",
        "msg_noise_freq": "Target f={f:.2f} Hz is outside measured PSD range ({fmin:.2g}-{fmax:.2g} Hz); boundary value was used.",
        "sec_noise": "Noise & D*",
        "msg_noise_1f": "1/f pink noise detected (gamma={gamma:.2f} below 10 Hz). Shot-noise D* ({dshot:.2e}) overstates measured D* ({dmeas:.2e}) by {ratio:.1f}x. Do not substitute sqrt(Sn*B) white-noise scaling across 1/f bands.",
        "msg_noise_over": "Shot-noise D* ({dshot:.2e}) exceeds measured D* ({dmeas:.2e}) by {ratio:.1f}x. Report D* using measured noise current density at {f:.2f} Hz.",
        "msg_noise_ok": "Measured D* ({dmeas:.2e} Jones) is consistent with dark-current shot floor (ratio={ratio:.2f}x).",
        "msg_noise_missing": "No measured noise PSD provided. For sub-pA CCPS dark currents, textbook shot-noise D* frequently inflates detectivity by orders of magnitude.",
        "sec_ldr": "Sublinear R / LDR",
        "msg_ldr_red": "Strongly sublinear exponent alpha={alpha:.2f}. Do not linearly extrapolate NEP or LDR down to the noise floor.",
        "msg_ldr_amber": "Non-unit exponent alpha={alpha:.2f}. State the power range where R is evaluated and avoid linear extrapolation.",
        "msg_ldr_green": "Near-linear response (alpha={alpha:.2f}) across the tested power window.",
        "sec_eqe": "EQE & Gain",
        "msg_eqe_gain": "Calculated EQE is {eqe:.0f}% (>100%). Explicitly label this as photoconductive gain and verify illuminated spot size vs. active area.",
        "iv_upload": "Upload Dual-Sweep I-V CSV (voltage_v, i_forward_a, i_reverse_a)",
        "dl_demo_iv": "Download Demo I-V CSV",
        "demo_iv_info": "Showing built-in CCPS/MoS2 demo dual-sweep curve with hysteresis.",
        "m_vmax": "Max |V| sweep",
        "m_hyst_delta": "Hysteresis delta (max)",
        "m_hyst_rel": "Relative hysteresis",
        "iv_caption": "For CCPS, compare fast vs. slow scan rates (e.g., 0.3 vs. 0.03 V/s) to separate Cu+ drift from interface traps.",
        "sum_iv_vmax": "I-V max |V|",
        "sum_iv_vmax_note": "Sweep rate={sr} V/s",
        "sum_iv_hyst": "I-V hysteresis",
        "sum_iv_hyst_note": "Max delta={delta:.2e} A",
        "sec_sweep": "Cu+ Sweep Metadata",
        "msg_sweep_missing": "Sweep rate is unrecorded (0 V/s). Mobile Cu+ redistribution in CCPS depends heavily on scan speed; record sweep rate and pre-bias history.",
        "sec_bias": "Cu+ Bias Range",
        "msg_bias_high": "Sweep reaches {vmax:.2f} V (>0.8 V). Check whether ionic drift or poling contributes to apparent photoresponse.",
        "sec_hyst": "I-V Hysteresis",
        "msg_hyst_high": "Noticeable hysteresis ({hyst:.1f}%). Compare fast vs. slow scan rates (e.g., 0.3 vs. 0.03 V/s) to isolate Cu+ drift from interface traps.",
        "msg_hyst_ok": "Low dual-sweep hysteresis ({hyst:.1f}%).",
        "sec_zero_bias": "Zero-Bias Origin",
        "msg_zero_bias_blank": "Contacts / polar-axis notes are blank. Document electrode symmetry, flake polar a-axis, and poling history before claiming self-powered BPVE vs. junction built-in field.",
        "tr_upload": "Upload Transient CSV (time_s, current_a) — single OFF -> ON -> OFF pulse",
        "dl_demo_tr": "Download Demo Pulse CSV",
        "demo_tr_info": "Showing built-in asymmetric QD/heterostructure-like pulse trace.",
        "m_tau_r": "10-90% rise tau_r",
        "m_tau_f": "90-10% fall tau_f",
        "m_asym": "Asymmetry tau_f / tau_r",
        "sum_tr": "Rise / Fall (10-90%)",
        "sum_tr_note": "Asymmetry={asym:.1f}x",
        "sec_tr": "Transient Asymmetry",
        "msg_tr_asym": "Fall time ({tf:.1f} ms) is {asym:.1f}x slower than rise time ({tr_ms:.1f} ms), consistent with trap release / persistent photoconductivity. Do not equate pulse edges to intrinsic carrier lifetime.",
        "msg_tr_ok": "Balanced pulse edges (tau_r={tr_ms:.1f} ms, tau_f={tf:.1f} ms).",
        "sec_tr_parse": "Transient Parsing",
        "msg_tr_parse": "Could not isolate clean 10-90% rise and fall edges. Ensure the CSV contains one complete OFF -> ON -> OFF pulse.",
        "fet_header": "A. 2D-FET Transfer-Curve Mobility & Fringe-Current Check",
        "w_um": "Channel width W (um)",
        "l_um": "Channel length L (um)",
        "c_ox": "Gate C_ox (nF/cm^2)",
        "c_ox_help": "~11.5 nF/cm^2 for 300 nm SiO2",
        "v_ds": "Drain bias |V_ds| (V)",
        "ch_patterned": "Channel is patterned/etched to match electrode width W",
        "smooth_gm": "Apply 3-point smoothing before dI_D/dV_G",
        "fet_upload": "Upload Transfer Curve CSV (vg_v, id_a; optional: id_rev_a)",
        "dl_demo_fet": "Download Demo FET CSV",
        "demo_fet_info": "Showing built-in MoS2/CCPS demo transfer curve (W/L = 0.4, unpatterned flake).",
        "m_wl": "W / L ratio",
        "m_gm": "Peak g_m (S)",
        "m_mu": "Apparent mu_FE (cm^2/Vs)",
        "m_onoff": "On / Off ratio",
        "sum_wl": "FET W / L",
        "sum_wl_pat": "Patterned",
        "sum_wl_unpat": "Unpatterned flake",
        "sum_mu": "Apparent mu_FE",
        "sum_mu_note": "g_m={gm:.2e} S, V_ds={vds:.3f} V",
        "sum_onoff": "FET On / Off",
        "sum_onoff_note": "Forward sweep",
        "sum_fet_hyst": "FET transfer hysteresis",
        "sum_fet_hyst_note": "Forward vs. reverse I_D",
        "sec_fringe": "FET Fringe Currents",
        "msg_fringe_red": "Unpatterned channel with narrow W/L={wl:.2f} (heuristic <2.0). High risk of fringe currents inflating mu_FE; pattern the channel or verify with FEM before reporting textbook mu_FE.",
        "msg_fringe_unpat_wide": "Unpatterned channel extends outside electrode width W (W/L={wl:.2f}). Consider FEM verification or isolation etching to rule out fringe-current overestimation.",
        "msg_fringe_pat_narrow": "Patterned narrow channel (W/L={wl:.2f}, heuristic <2.0). Verify fringe-field effects on apparent mu_FE.",
        "msg_fringe_ok": "Patterned channel with W/L={wl:.2f} lowers fringe-current risk (still verify contact resistance).",
        "sec_fet_hyst": "FET Transfer Hysteresis",
        "msg_fet_hyst_high": "Forward/reverse transfer hysteresis is {hyst:.1f}%. Check trap states or mobile Cu+ bias history before citing single-sweep mu_FE.",
        "msg_fet_hyst_missing": "No reverse sweep (`id_rev_a`) provided. Record dual-sweep transfer curves to quantify hysteresis.",
        "raman_header": "B. CCPS (CuCrP2S6) Pre-Transfer Raman Peak Checklist",
        "raman_caption": (
            "Enter fitted bare-CCPS Raman peak positions (cm^-1), or leave at 0 if unrecorded. "
            "Verify the ~378 cm^-1 P-P mode before PDMS transfer because it lies close to MoS2's in-plane mode."
        ),
        "raman_obs_label": "{mode} (ref ~{ref:.0f})",
        "not_recorded": "(not recorded)",
        "mos2_note_label": "Optional MoS2 flake Raman / thickness notes",
        "raman_cols": ["CCPS Mode", "Ref (cm^-1)", "Observed (cm^-1)", "Delta (cm^-1)", "Status"],
        "sec_raman": "CCPS Raman Verification",
        "msg_raman_empty": "No CCPS Raman peaks recorded yet. Log bare-flake modes (~204, ~266, ~378, ~591 cm^-1) prior to dry transfer.",
        "msg_raman_red": "At least one Raman mode deviates by >12 cm^-1 ({matched}/{entered} matched within +-5 cm^-1). Re-verify flake phase and spectrometer calibration.",
        "msg_raman_green": "All 4 CCPS reference Raman modes match within +-5 cm^-1.",
        "msg_raman_amber": "{matched}/4 CCPS modes matched within +-5 cm^-1 ({entered}/4 entered). Check calibration, laser heating, or missing peaks.",
        "err_csv_read": "Could not read CSV file: {exc}",
        "err_csv_missing": "Missing column(s): {missing}. Expected: {expected}",
        "err_csv_empty": "No valid numeric rows remained after parsing.",
        "sum_header": "Audit Findings Summary",
        "sum_device": "Device",
        "sum_metric_cols": ["Metric", "Value", "Notes"],
        "dl_report": "Download Audit Report (.md)",
        "sev_RED": "RED",
        "sev_AMBER": "AMBER",
        "sev_GREEN": "GREEN",
        "sev_PENDING": "PENDING",
        "ref_label": "Ref",
        "rep_title": "# CCPS/MoS2 Audit Report — {dev}",
        "rep_gen": "- Generated: {ts}",
        "rep_area": "- Active area: {a_um2:.2f} um^2 ({a_cm2:.2e} cm^2)",
        "rep_opt": "- Wavelength: {wl:.1f} nm | I_dark: {idark:.2e} A | Target f: {f:.2f} Hz",
        "rep_pmode": "- Power mode: {mode}",
        "rep_spot_suffix": " (spot diameter={spot:.1f} um)",
        "rep_iv": "- I-V sweep rate: {sr} V/s | Contacts / polar axis: {notes}",
        "rep_fet": "- FET geometry: W={w:.1f} um, L={l:.1f} um (W/L={wl:.2f}), C_ox={cox:.1f} nF/cm^2, V_ds={vds:.3f} V, patterned={pat}",
        "rep_yes": "Yes",
        "rep_no": "No",
        "rep_summary": "Summary: **{red} RED | {amb} AMBER | {grn} GREEN**",
        "rep_metrics_hdr": "## Numeric Metrics Summary",
        "rep_checks_hdr": "## Detailed Audit Checks",
        "rep_raman_hdr": "## CCPS Pre-Transfer Raman Checklist",
        "rep_mos2_note": "\nMoS2 flake notes: {note}",
    },
    "zh-TW": {
        "app_title": "CCPS/MoS2 光電探測器與 2D-FET 稽核工具 (v0.3)",
        "app_caption": "100% 本機端運算 — 你的原始 FYP CSV 數據永遠不會離開你的電腦。",
        "sb_header": "元件參數與紀錄",
        "device_id": "元件編號 / 樣品名稱",
        "area_um2": "有效面積 A (um^2)",
        "wavelength_nm": "激發波長 (nm)",
        "i_dark_a": "暗電流 I_dark (A)",
        "op_freq_hz": "目標調變頻率 f (Hz)",
        "power_mode_header": "光功率輸入模式",
        "power_mode_label": "CSV 中 `power_uw` 代表：",
        "power_direct": "落在有效面積上的功率 (uW)",
        "power_spot": "總光束功率 (uW) + 光斑直徑",
        "spot_diam": "圓形光斑直徑 (um)",
        "sweep_rate": "I-V 掃描速率 (V/s，未記錄請填 0)",
        "electrode_notes": "電極金屬 / 極軸備註",
        "benchmarks_caption": (
            "核心文獻基準：Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025 年 11 月)；"
            "Kim et al., ACS Nano 19(41), 36614-36625 (2025 年 10 月)；"
            "Deng et al., ACS Photonics 13(7), 1752-1756 (2026 年 4 月)。"
        ),
        "tab1": "1. 功率、EQE 與雜訊 / D*",
        "tab2": "2. 雙向 I-V（Cu+ 遲滯檢查）",
        "tab3": "3. 暫態脈衝（10-90% 上下緣）",
        "tab4": "4. 2D-FET 遷移率與 CCPS 拉曼",
        "pwr_upload": "上傳光電流對功率 CSV (power_uw, iph_a)",
        "dl_demo_pwr": "下載功率範例 CSV",
        "noise_upload": "選填：雜訊 PSD CSV (freq_hz, noise_a_per_rthz)",
        "dl_demo_noise": "下載雜訊範例 CSV",
        "demo_pwr_info": "目前顯示內建 CCPS/MoS2 範例數據（次線性 alpha ~ 0.62 與 1/f 雜訊）{suffix}。",
        "demo_pwr_spot_suffix": "（已依左側欄光斑直徑換算為總光束功率）",
        "spot_overfilled": "光斑大於元件：A_spot={a_spot:.1f} um^2，重疊比例={ov:.3f}，中位功率密度 P_D={pd_med:.2e} W/cm^2",
        "spot_underfilled": "光斑小於元件：A_spot={a_spot:.1f} um^2 < A_dev={a_dev:.1f} um^2；改以 A_spot 計算 D*",
        "tophat_suffix": "（均勻平頂光束近似）。",
        "mode_direct_val": "直接對應有效面積",
        "mode_direct_note": "A={a_um2:.1f} um^2",
        "m_alpha": "冪律指數 alpha",
        "m_r": "中位響應度 R (A/W)",
        "m_eqe": "中位 R 對應 EQE",
        "m_dstar_shot": "散粒雜訊 D* (Jones)",
        "no_noise_title": "請上傳雜訊 PSD CSV\n以稽核 D*",
        "sum_overlap": "光斑重疊比例",
        "sum_mode": "光功率輸入模式",
        "sum_alpha": "冪律指數 alpha",
        "sum_alpha_note": "Iph ~ P^alpha",
        "sum_r": "中位響應度 R",
        "sum_r_note": "波長 {wl:.0f} nm",
        "sum_eqe": "EQE（中位 R）",
        "sum_eqe_note": "超過 100% 表光電導增益",
        "sum_dstar_shot": "散粒雜訊 D*",
        "sum_dstar_shot_note": "I_dark={idark:.2e} A",
        "sum_dstar_meas": "實測雜訊 D*（f 處）",
        "sum_dstar_meas_note": "{f:.2f} Hz 雙對數內插",
        "sum_ratio": "D*_shot / D*_meas 倍率",
        "sum_ratio_note": "低頻 PSD 斜率 gamma={gamma:.2f}",
        "sec_spot": "光斑未填滿元件",
        "msg_spot_under": "光斑面積 ({a_spot:.1f} um^2) 小於有效面積 ({a_dev:.1f} um^2)，已改用受照光斑面積計算 D* 與功率密度。",
        "sec_noise_freq": "雜訊頻率範圍",
        "msg_noise_freq": "目標頻率 f={f:.2f} Hz 超出實測 PSD 範圍 ({fmin:.2g}-{fmax:.2g} Hz)，已暫用邊界值。",
        "sec_noise": "雜訊與 D*",
        "msg_noise_1f": "偵測到 1/f 粉紅雜訊（10 Hz 以下 gamma={gamma:.2f}）。散粒雜訊估算 D* ({dshot:.2e}) 較實測 D* ({dmeas:.2e}) 高估 {ratio:.1f} 倍；切勿在 1/f 頻段套用 sqrt(Sn*B) 白雜訊換算。",
        "msg_noise_over": "散粒雜訊 D* ({dshot:.2e}) 較實測 D* ({dmeas:.2e}) 高估 {ratio:.1f} 倍，請改用 {f:.2f} Hz 的實測雜訊電流密度計算 D*。",
        "msg_noise_ok": "實測 D* ({dmeas:.2e} Jones) 與暗電流散粒雜訊下限一致（倍率={ratio:.2f}x）。",
        "msg_noise_missing": "未提供實測雜訊 PSD。對於次皮安（sub-pA）級 CCPS 暗電流，僅用散粒雜訊公式常使 D* 虛高數個數量級。",
        "sec_ldr": "次線性 R / LDR",
        "msg_ldr_red": "呈現強烈次線性（alpha={alpha:.2f}），切勿將 NEP 或線性動態範圍（LDR）線性外推至雜訊底層。",
        "msg_ldr_amber": "指數 alpha={alpha:.2f} 偏離 1，請明確標示評估 R 的光功率區間並避免線性外推。",
        "msg_ldr_green": "在量測功率範圍內呈接近線性響應（alpha={alpha:.2f}）。",
        "sec_eqe": "EQE 與增益",
        "msg_eqe_gain": "計算得 EQE 為 {eqe:.0f}%（>100%）。請明確標示為光電導增益，並再次確認受照光斑與有效面積。",
        "iv_upload": "上傳雙向掃描 I-V CSV (voltage_v, i_forward_a, i_reverse_a)",
        "dl_demo_iv": "下載 I-V 範例 CSV",
        "demo_iv_info": "目前顯示內建含遲滯之 CCPS/MoS2 雙向掃描範例曲線。",
        "m_vmax": "最大掃描 |V|",
        "m_hyst_delta": "最大遲滯電流差",
        "m_hyst_rel": "相對遲滯比例",
        "iv_caption": "針對 CCPS，建議對比快／慢掃描速率（如 0.3 與 0.03 V/s），以區分 Cu+ 離子遷移與介面缺陷。",
        "sum_iv_vmax": "I-V 最大 |V|",
        "sum_iv_vmax_note": "掃描速率={sr} V/s",
        "sum_iv_hyst": "I-V 遲滯比例",
        "sum_iv_hyst_note": "最大差值={delta:.2e} A",
        "sec_sweep": "Cu+ 掃描條件紀錄",
        "msg_sweep_missing": "尚未記錄掃描速率（0 V/s）。CCPS 中可動 Cu+ 離子重新分佈高度依賴掃描速度，請補記掃描速率與預偏壓歷史。",
        "sec_bias": "Cu+ 偏壓範圍",
        "msg_bias_high": "掃描電壓達 {vmax:.2f} V（>0.8 V），請確認是否有離子漂移或極化效應混入光響應。",
        "sec_hyst": "I-V 遲滯",
        "msg_hyst_high": "遲滯明顯（{hyst:.1f}%）。建議比較快慢掃描速率（如 0.3 與 0.03 V/s），以分離 Cu+ 遷移與介面缺陷影響。",
        "msg_hyst_ok": "雙向掃描遲滯較低（{hyst:.1f}%）。",
        "sec_zero_bias": "零偏壓電流來源",
        "msg_zero_bias_blank": "電極金屬／極軸備註為空白。在宣稱自供電體光電效應（BPVE）或異質接面內建電場前，請先記錄電極對稱性、極軸 a 方向及預偏壓極化紀錄。",
        "tr_upload": "上傳暫態脈衝 CSV (time_s, current_a) — 單一 OFF -> ON -> OFF 週期",
        "dl_demo_tr": "下載脈衝範例 CSV",
        "demo_tr_info": "目前顯示內建不對稱量子點／異質結構風格暫態脈衝範例。",
        "m_tau_r": "10-90% 上升 tau_r",
        "m_tau_f": "90-10% 下降 tau_f",
        "m_asym": "不對稱度 tau_f / tau_r",
        "sum_tr": "上升 / 下降 (10-90%)",
        "sum_tr_note": "不對稱度={asym:.1f}x",
        "sec_tr": "暫態不對稱性",
        "msg_tr_asym": "下降時間（{tf:.1f} ms）比上升時間（{tr_ms:.1f} ms）慢 {asym:.1f} 倍，符合缺陷釋放／持續性光電導特徵，切勿將脈衝邊緣時間直接視為本質載子壽命。",
        "msg_tr_ok": "脈衝上下緣對稱（tau_r={tr_ms:.1f} ms，tau_f={tf:.1f} ms）。",
        "sec_tr_parse": "暫態邊緣解析",
        "msg_tr_parse": "無法辨識完整的 10-90% 上升與下降緣，請確認 CSV 僅包含單一完整的 OFF -> ON -> OFF 脈衝。",
        "fet_header": "A. 2D-FET 轉移曲線遷移率與邊緣電流檢查",
        "w_um": "通道寬度 W (um)",
        "l_um": "通道長度 L (um)",
        "c_ox": "閘極電容 C_ox (nF/cm^2)",
        "c_ox_help": "300 nm SiO2 約為 11.5 nF/cm^2",
        "v_ds": "汲源偏壓 |V_ds| (V)",
        "ch_patterned": "通道已圖案化／蝕刻至與電極寬度 W 一致",
        "smooth_gm": "計算 dI_D/dV_G 前先套用 3 點平滑",
        "fet_upload": "上傳轉移曲線 CSV (vg_v, id_a；選填：id_rev_a)",
        "dl_demo_fet": "下載 FET 範例 CSV",
        "demo_fet_info": "目前顯示內建 MoS2/CCPS 範例轉移曲線（W/L = 0.4，未圖案化薄片）。",
        "m_wl": "W / L 比例",
        "m_gm": "峰值跨導 g_m (S)",
        "m_mu": "表觀 mu_FE (cm^2/Vs)",
        "m_onoff": "開關比 On / Off",
        "sum_wl": "FET W / L",
        "sum_wl_pat": "已圖案化",
        "sum_wl_unpat": "未圖案化薄片",
        "sum_mu": "表觀 mu_FE",
        "sum_mu_note": "g_m={gm:.2e} S，V_ds={vds:.3f} V",
        "sum_onoff": "FET 開關比",
        "sum_onoff_note": "正向掃描",
        "sum_fet_hyst": "FET 轉移遲滯",
        "sum_fet_hyst_note": "正向對反向 I_D",
        "sec_fringe": "FET 邊緣電流",
        "msg_fringe_red": "未圖案化通道且 W/L={wl:.2f} 偏窄（經驗門檻 <2.0），邊緣電流極易高估 mu_FE；建議先圖案化通道或以有限元素法（FEM）驗證。",
        "msg_fringe_unpat_wide": "未圖案化通道延伸出電極寬度 W 之外（W/L={wl:.2f}），建議進行 FEM 評估或隔離蝕刻以排除邊緣電流高估風險。",
        "msg_fringe_pat_narrow": "已圖案化之窄通道（W/L={wl:.2f}，經驗門檻 <2.0），仍請留意邊緣場對表觀 mu_FE 的影響。",
        "msg_fringe_ok": "已圖案化且 W/L={wl:.2f} 可降低邊緣電流風險（仍需確認接觸電阻影響）。",
        "sec_fet_hyst": "FET 轉移遲滯",
        "msg_fet_hyst_high": "正反掃轉移曲線遲滯達 {hyst:.1f}%，引用單掃 mu_FE 前請先檢查缺陷態或可動 Cu+ 偏壓歷史。",
        "msg_fet_hyst_missing": "未提供反向掃描欄位（`id_rev_a`），建議量測雙向轉移曲線以量化遲滯。",
        "raman_header": "B. CCPS (CuCrP2S6) 轉移前拉曼峰檢查表",
        "raman_caption": "填入純 CCPS 薄片擬合後的拉曼峰位（cm^-1），未量測則維持 0。~378 cm^-1 的 P-P 峰鄰近 MoS2 面內模，建議於 PDMS 乾轉移前先確認。",
        "raman_obs_label": "{mode}（參考 ~{ref:.0f}）",
        "not_recorded": "（未記錄）",
        "mos2_note_label": "選填：MoS2 薄片拉曼／厚度備註",
        "raman_cols": ["CCPS 拉曼模", "參考值 (cm^-1)", "實測值 (cm^-1)", "偏差 (cm^-1)", "狀態"],
        "sec_raman": "CCPS 拉曼驗證",
        "msg_raman_empty": "尚未輸入 CCPS 拉曼峰位，建議於乾轉移前記錄純薄片特徵峰（~204、~266、~378、~591 cm^-1）。",
        "msg_raman_red": "至少有一個拉曼峰偏差超過 12 cm^-1（{matched}/{entered} 個位於 +-5 cm^-1 內），請重新確認晶相與光譜儀校正。",
        "msg_raman_green": "全部 4 個 CCPS 參考拉曼峰皆落於 +-5 cm^-1 範圍內。",
        "msg_raman_amber": "{matched}/4 個 CCPS 特徵峰落於 +-5 cm^-1 內（已輸入 {entered}/4 個），請確認校正、雷射加熱效應或遺漏峰位。",
        "err_csv_read": "無法讀取 CSV 檔案：{exc}",
        "err_csv_missing": "缺少必要欄位：{missing}。需要欄位：{expected}",
        "err_csv_empty": "解析後無有效數值列。",
        "sum_header": "稽核結果總結",
        "sum_device": "元件",
        "sum_metric_cols": ["指標", "數值", "備註"],
        "dl_report": "下載稽核報告 (.md)",
        "sev_RED": "紅燈 (RED)",
        "sev_AMBER": "黃燈 (AMBER)",
        "sev_GREEN": "綠燈 (GREEN)",
        "sev_PENDING": "待補",
        "ref_label": "出處",
        "rep_title": "# CCPS/MoS2 稽核報告 — {dev}",
        "rep_gen": "- 產生時間：{ts}",
        "rep_area": "- 有效面積：{a_um2:.2f} um^2 ({a_cm2:.2e} cm^2)",
        "rep_opt": "- 波長：{wl:.1f} nm | I_dark：{idark:.2e} A | 目標頻率：{f:.2f} Hz",
        "rep_pmode": "- 光功率模式：{mode}",
        "rep_spot_suffix": "（光斑直徑={spot:.1f} um）",
        "rep_iv": "- I-V 掃描速率：{sr} V/s | 電極與極軸備註：{notes}",
        "rep_fet": "- FET 幾何：W={w:.1f} um, L={l:.1f} um (W/L={wl:.2f}), C_ox={cox:.1f} nF/cm^2, V_ds={vds:.3f} V, 已圖案化={pat}",
        "rep_yes": "是",
        "rep_no": "否",
        "rep_summary": "總計：**{red} 紅燈 | {amb} 黃燈 | {grn} 綠燈**",
        "rep_metrics_hdr": "## 數值指標總表",
        "rep_checks_hdr": "## 詳細稽核項目",
        "rep_raman_hdr": "## CCPS 轉移前拉曼峰檢查表",
        "rep_mos2_note": "\nMoS2 薄片備註：{note}",
    },
    "zh-CN": {
        "app_title": "CCPS/MoS2 光电探测器与 2D-FET 审核工具 (v0.3)",
        "app_caption": "100% 本地端计算 — 你的原始 FYP CSV 数据永远不会离开你的电脑。",
        "sb_header": "器件参数与记录",
        "device_id": "器件编号 / 样品名称",
        "area_um2": "有效面积 A (um^2)",
        "wavelength_nm": "激发波长 (nm)",
        "i_dark_a": "暗电流 I_dark (A)",
        "op_freq_hz": "目标调制频率 f (Hz)",
        "power_mode_header": "光功率输入模式",
        "power_mode_label": "CSV 中 `power_uw` 代表：",
        "power_direct": "落在有效面积上的功率 (uW)",
        "power_spot": "总光束功率 (uW) + 光斑直径",
        "spot_diam": "圆形光斑直径 (um)",
        "sweep_rate": "I-V 扫描速率 (V/s，未记录请填 0)",
        "electrode_notes": "电极金属 / 极轴备注",
        "benchmarks_caption": (
            "核心文献基准：Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025 年 11 月)；"
            "Kim et al., ACS Nano 19(41), 36614-36625 (2025 年 10 月)；"
            "Deng et al., ACS Photonics 13(7), 1752-1756 (2026 年 4 月)。"
        ),
        "tab1": "1. 功率、EQE 与噪声 / D*",
        "tab2": "2. 双向 I-V（Cu+ 迟滞检查）",
        "tab3": "3. 瞬态脉冲（10-90% 上下沿）",
        "tab4": "4. 2D-FET 迁移率与 CCPS 拉曼",
        "pwr_upload": "上传光电流对功率 CSV (power_uw, iph_a)",
        "dl_demo_pwr": "下载功率示例 CSV",
        "noise_upload": "选填：噪声 PSD CSV (freq_hz, noise_a_per_rthz)",
        "dl_demo_noise": "下载噪声示例 CSV",
        "demo_pwr_info": "当前显示内置 CCPS/MoS2 示例数据（亚线性 alpha ~ 0.62 与 1/f 噪声）{suffix}。",
        "demo_pwr_spot_suffix": "（已按左侧栏光斑直径换算为总光束功率）",
        "spot_overfilled": "光斑覆盖器件：A_spot={a_spot:.1f} um^2，重叠比例={ov:.3f}，中位功率密度 P_D={pd_med:.2e} W/cm^2",
        "spot_underfilled": "光斑小于器件：A_spot={a_spot:.1f} um^2 < A_dev={a_dev:.1f} um^2；改用 A_spot 计算 D*",
        "tophat_suffix": "（均匀平顶光束近似）。",
        "mode_direct_val": "直接对应有效面积",
        "mode_direct_note": "A={a_um2:.1f} um^2",
        "m_alpha": "幂律指数 alpha",
        "m_r": "中位响应度 R (A/W)",
        "m_eqe": "中位 R 对应 EQE",
        "m_dstar_shot": "散粒噪声 D* (Jones)",
        "no_noise_title": "请上传噪声 PSD CSV\n以审核 D*",
        "sum_overlap": "光斑重叠比例",
        "sum_mode": "光功率输入模式",
        "sum_alpha": "幂律指数 alpha",
        "sum_alpha_note": "Iph ~ P^alpha",
        "sum_r": "中位响应度 R",
        "sum_r_note": "波长 {wl:.0f} nm",
        "sum_eqe": "EQE（中位 R）",
        "sum_eqe_note": "超过 100% 表光电导增益",
        "sum_dstar_shot": "散粒噪声 D*",
        "sum_dstar_shot_note": "I_dark={idark:.2e} A",
        "sum_dstar_meas": "实测噪声 D*（f 处）",
        "sum_dstar_meas_note": "{f:.2f} Hz 双对数插值",
        "sum_ratio": "D*_shot / D*_meas 倍率",
        "sum_ratio_note": "低频 PSD 斜率 gamma={gamma:.2f}",
        "sec_spot": "光斑未填满器件",
        "msg_spot_under": "光斑面积 ({a_spot:.1f} um^2) 小于有效面积 ({a_dev:.1f} um^2)，已改用受照光斑面积计算 D* 与功率密度。",
        "sec_noise_freq": "噪声频率范围",
        "msg_noise_freq": "目标频率 f={f:.2f} Hz 超出实测 PSD 范围 ({fmin:.2g}-{fmax:.2g} Hz)，已暂用边界值。",
        "sec_noise": "噪声与 D*",
        "msg_noise_1f": "检测到 1/f 粉红噪声（10 Hz 以下 gamma={gamma:.2f}）。散粒噪声估算 D* ({dshot:.2e}) 较实测 D* ({dmeas:.2e}) 高估 {ratio:.1f} 倍；切勿在 1/f 频段套用 sqrt(Sn*B) 白噪声换算。",
        "msg_noise_over": "散粒噪声 D* ({dshot:.2e}) 较实测 D* ({dmeas:.2e}) 高估 {ratio:.1f} 倍，请改用 {f:.2f} Hz 处的实测噪声电流密度计算 D*。",
        "msg_noise_ok": "实测 D* ({dmeas:.2e} Jones) 与暗电流散粒噪声下限一致（倍率={ratio:.2f}x）。",
        "msg_noise_missing": "未提供实测噪声 PSD。对于亚皮安（sub-pA）级 CCPS 暗电流，仅用散粒噪声公式常使 D* 虚高数个数量级。",
        "sec_ldr": "亚线性 R / LDR",
        "msg_ldr_red": "呈现强烈亚线性（alpha={alpha:.2f}），切勿将 NEP 或线性动态范围（LDR）线性外推至噪声底层。",
        "msg_ldr_amber": "指数 alpha={alpha:.2f} 偏离 1，请明确标明评估 R 的光功率区间并避免线性外推。",
        "msg_ldr_green": "在测试功率范围内呈接近线性响应（alpha={alpha:.2f}）。",
        "sec_eqe": "EQE 与增益",
        "msg_eqe_gain": "计算得 EQE 为 {eqe:.0f}%（>100%）。请明确标注为光电导增益，并再次确认受照光斑与有效面积。",
        "iv_upload": "上传双向扫描 I-V CSV (voltage_v, i_forward_a, i_reverse_a)",
        "dl_demo_iv": "下载 I-V 示例 CSV",
        "demo_iv_info": "当前显示内置含迟滞的 CCPS/MoS2 双向扫描示例曲线。",
        "m_vmax": "最大扫描 |V|",
        "m_hyst_delta": "最大迟滞电流差",
        "m_hyst_rel": "相对迟滞比例",
        "iv_caption": "针对 CCPS，建议对比快/慢扫描速率（如 0.3 与 0.03 V/s），以区分 Cu+ 离子迁移与界面缺陷。",
        "sum_iv_vmax": "I-V 最大 |V|",
        "sum_iv_vmax_note": "扫描速率={sr} V/s",
        "sum_iv_hyst": "I-V 迟滞比例",
        "sum_iv_hyst_note": "最大差值={delta:.2e} A",
        "sec_sweep": "Cu+ 扫描条件记录",
        "msg_sweep_missing": "尚未记录扫描速率（0 V/s）。CCPS 中可动 Cu+ 离子重新分布高度依赖扫描速度，请补记扫描速率与预偏压历史。",
        "sec_bias": "Cu+ 偏压范围",
        "msg_bias_high": "扫描电压达 {vmax:.2f} V（>0.8 V），请确认是否有离子漂移或极化效应混入光响应。",
        "sec_hyst": "I-V 迟滞",
        "msg_hyst_high": "迟滞明显（{hyst:.1f}%）。建议比较快慢扫描速率（如 0.3 与 0.03 V/s），以分离 Cu+ 迁移与界面缺陷影响。",
        "msg_hyst_ok": "双向扫描迟滞较低（{hyst:.1f}%）。",
        "sec_zero_bias": "零偏压电流来源",
        "msg_zero_bias_blank": "电极金属/极轴备注为空。在宣称自供电体光伏效应（BPVE）或异质结内建电场前，请先记录电极对称性、极轴 a 方向及预偏压极化历史。",
        "tr_upload": "上传瞬态脉冲 CSV (time_s, current_a) — 单一 OFF -> ON -> OFF 周期",
        "dl_demo_tr": "下载脉冲示例 CSV",
        "demo_tr_info": "当前显示内置不对称量子点/异质结构风格瞬态脉冲示例。",
        "m_tau_r": "10-90% 上升 tau_r",
        "m_tau_f": "90-10% 下降 tau_f",
        "m_asym": "不对称度 tau_f / tau_r",
        "sum_tr": "上升 / 下降 (10-90%)",
        "sum_tr_note": "不对称度={asym:.1f}x",
        "sec_tr": "瞬态不对称性",
        "msg_tr_asym": "下降时间（{tf:.1f} ms）比上升时间（{tr_ms:.1f} ms）慢 {asym:.1f} 倍，符合缺陷释放/持续性光电导特征，切勿将脉冲边缘时间直接等同于本征载流子寿命。",
        "msg_tr_ok": "脉冲上下沿对称（tau_r={tr_ms:.1f} ms，tau_f={tf:.1f} ms）。",
        "sec_tr_parse": "瞬态边缘解析",
        "msg_tr_parse": "无法识别完整的 10-90% 上升与下降沿，请确认 CSV 仅包含单个完整的 OFF -> ON -> OFF 脉冲。",
        "fet_header": "A. 2D-FET 转移曲线迁移率与边缘电流检查",
        "w_um": "沟道宽度 W (um)",
        "l_um": "沟道长度 L (um)",
        "c_ox": "栅极电容 C_ox (nF/cm^2)",
        "c_ox_help": "300 nm SiO2 约为 11.5 nF/cm^2",
        "v_ds": "漏源偏压 |V_ds| (V)",
        "ch_patterned": "沟道已图形化/刻蚀至与电极宽度 W 一致",
        "smooth_gm": "计算 dI_D/dV_G 前先应用 3 点平滑",
        "fet_upload": "上传转移曲线 CSV (vg_v, id_a；选填：id_rev_a)",
        "dl_demo_fet": "下载 FET 示例 CSV",
        "demo_fet_info": "当前显示内置 MoS2/CCPS 示例转移曲线（W/L = 0.4，未图形化薄片）。",
        "m_wl": "W / L 比例",
        "m_gm": "峰值跨导 g_m (S)",
        "m_mu": "表观 mu_FE (cm^2/Vs)",
        "m_onoff": "开关比 On / Off",
        "sum_wl": "FET W / L",
        "sum_wl_pat": "已图形化",
        "sum_wl_unpat": "未图形化薄片",
        "sum_mu": "表观 mu_FE",
        "sum_mu_note": "g_m={gm:.2e} S，V_ds={vds:.3f} V",
        "sum_onoff": "FET 开关比",
        "sum_onoff_note": "正向扫描",
        "sum_fet_hyst": "FET 转移迟滞",
        "sum_fet_hyst_note": "正向对反向 I_D",
        "sec_fringe": "FET 边缘电流",
        "msg_fringe_red": "未图形化沟道且 W/L={wl:.2f} 偏窄（经验阈值 <2.0），边缘电流极易高估 mu_FE；建议先图形化沟道或以有限元法（FEM）验证。",
        "msg_fringe_unpat_wide": "未图形化沟道延伸出电极宽度 W 之外（W/L={wl:.2f}），建议进行 FEM 评估或隔离刻蚀以排除边缘电流高估风险。",
        "msg_fringe_pat_narrow": "已图形化的窄沟道（W/L={wl:.2f}，经验阈值 <2.0），仍请留意边缘场对表观 mu_FE 的影响。",
        "msg_fringe_ok": "已图形化且 W/L={wl:.2f} 可降低边缘电流风险（仍需确认接触电阻影响）。",
        "sec_fet_hyst": "FET 转移迟滞",
        "msg_fet_hyst_high": "正反扫转移曲线迟滞达 {hyst:.1f}%，引用单扫 mu_FE 前请先检查缺陷态或可动 Cu+ 偏压历史。",
        "msg_fet_hyst_missing": "未提供反向扫描列（`id_rev_a`），建议测试双向转移曲线以量化迟滞。",
        "raman_header": "B. CCPS (CuCrP2S6) 转移前拉曼峰检查表",
        "raman_caption": "填入纯 CCPS 薄片拟合后的拉曼峰位（cm^-1），未测量则维持 0。~378 cm^-1 的 P-P 峰邻近 MoS2 面内模，建议在 PDMS 干法转移前先确认。",
        "raman_obs_label": "{mode}（参考 ~{ref:.0f}）",
        "not_recorded": "（未记录）",
        "mos2_note_label": "选填：MoS2 薄片拉曼/厚度备注",
        "raman_cols": ["CCPS 拉曼模", "参考值 (cm^-1)", "实测值 (cm^-1)", "偏差 (cm^-1)", "状态"],
        "sec_raman": "CCPS 拉曼验证",
        "msg_raman_empty": "尚未输入 CCPS 拉曼峰位，建议在干法转移前记录纯薄片特征峰（~204、~266、~378、~591 cm^-1）。",
        "msg_raman_red": "至少有一个拉曼峰偏差超过 12 cm^-1（{matched}/{entered} 个位于 +-5 cm^-1 内），请重新确认晶相与光谱仪校准。",
        "msg_raman_green": "全部 4 个 CCPS 参考拉曼峰均落于 +-5 cm^-1 范围内。",
        "msg_raman_amber": "{matched}/4 个 CCPS 特征峰落于 +-5 cm^-1 内（已输入 {entered}/4 个），请确认校准、激光加热效应或遗漏峰位。",
        "err_csv_read": "无法读取 CSV 文件：{exc}",
        "err_csv_missing": "缺少必要列：{missing}。需要列：{expected}",
        "err_csv_empty": "解析后无有效数值行。",
        "sum_header": "审核结果总结",
        "sum_device": "器件",
        "sum_metric_cols": ["指标", "数值", "备注"],
        "dl_report": "下载审核报告 (.md)",
        "sev_RED": "红灯 (RED)",
        "sev_AMBER": "黄灯 (AMBER)",
        "sev_GREEN": "绿灯 (GREEN)",
        "sev_PENDING": "待补",
        "ref_label": "出处",
        "rep_title": "# CCPS/MoS2 审核报告 — {dev}",
        "rep_gen": "- 生成时间：{ts}",
        "rep_area": "- 有效面积：{a_um2:.2f} um^2 ({a_cm2:.2e} cm^2)",
        "rep_opt": "- 波长：{wl:.1f} nm | I_dark：{idark:.2e} A | 目标频率：{f:.2f} Hz",
        "rep_pmode": "- 光功率模式：{mode}",
        "rep_spot_suffix": "（光斑直径={spot:.1f} um）",
        "rep_iv": "- I-V 扫描速率：{sr} V/s | 电极与极轴备注：{notes}",
        "rep_fet": "- FET 几何：W={w:.1f} um, L={l:.1f} um (W/L={wl:.2f}), C_ox={cox:.1f} nF/cm^2, V_ds={vds:.3f} V, 已图形化={pat}",
        "rep_yes": "是",
        "rep_no": "否",
        "rep_summary": "总计：**{red} 红灯 | {amb} 黄灯 | {grn} 绿灯**",
        "rep_metrics_hdr": "## 数值指标总表",
        "rep_checks_hdr": "## 详细审核项目",
        "rep_raman_hdr": "## CCPS 转移前拉曼峰检查表",
        "rep_mos2_note": "\nMoS2 薄片备注：{note}",
    },
}


def tr(lang, key, **kwargs):
    template = TEXT[lang][key]
    return template.format(**kwargs) if kwargs else template


def make_demo_power():
    p_uw = np.array([0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    iph_a = 1.8e-6 * (p_uw ** 0.62)
    return pd.DataFrame({"power_uw": p_uw, "iph_a": iph_a})


def make_demo_noise():
    freqs = np.logspace(-1, 3, 40)
    white_in = 1.2e-14
    in_meas = np.sqrt((8e-14 ** 2) / freqs + white_in ** 2)
    return pd.DataFrame({"freq_hz": freqs, "noise_a_per_rthz": in_meas})


def make_demo_iv():
    v = np.linspace(-1.5, 1.5, 61)
    i_base = 2e-10 * v + 4e-10 * np.sinh(v * 0.9)
    loop = 3.2e-10 * np.exp(-((v - 0.1) ** 2) / 0.8)
    i_fwd = i_base + loop * 0.6 + 5e-11
    i_rev = i_base - loop * 0.6 + 2e-11
    return pd.DataFrame({"voltage_v": v, "i_forward_a": i_fwd, "i_reverse_a": i_rev})


def make_demo_transient():
    t = np.linspace(0, 2.0, 401)
    i_dark = 4e-13
    i_tr = np.full_like(t, i_dark)
    on_mask = (t >= 0.3) & (t < 1.0)
    off_mask = t >= 1.0
    i_tr[on_mask] = i_dark + 1.5e-6 * (1.0 - np.exp(-(t[on_mask] - 0.3) / 0.025))
    peak_val = i_tr[on_mask][-1]
    i_tr[off_mask] = i_dark + (peak_val - i_dark) * np.exp(-(t[off_mask] - 1.0) / 0.20)
    return pd.DataFrame({"time_s": t, "current_a": i_tr})


def make_demo_fet():
    vg = np.linspace(-40.0, 40.0, 81)
    s_slope = 2.2
    v_eff_fwd = s_slope * np.logaddexp(0.0, (vg - (-5.0)) / s_slope)
    v_eff_rev = s_slope * np.logaddexp(0.0, (vg - 1.5) / s_slope)
    k_lin = 18.0 * 11.5e-9 * (4.0 / 10.0) * 0.1
    id_fwd = 5e-13 + k_lin * (v_eff_fwd / (1.0 + 0.015 * v_eff_fwd))
    id_rev = 5e-13 + k_lin * (v_eff_rev / (1.0 + 0.015 * v_eff_rev))
    return pd.DataFrame({"vg_v": vg, "id_a": id_fwd, "id_rev_a": id_rev})


def df_to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def read_csv_clean(uploaded_file, required_cols, lang, optional_cols=None):
    optional_cols = optional_cols or []
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(tr(lang, "err_csv_read", exc=exc))
        return None
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(
            tr(
                lang,
                "err_csv_missing",
                missing=", ".join(missing),
                expected=", ".join(required_cols),
            )
        )
        return None
    for col in required_cols + [c for c in optional_cols if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required_cols)
    if df.empty:
        st.error(tr(lang, "err_csv_empty"))
        return None
    return df


def render_flag(sev, text, lang):
    label = tr(lang, f"sev_{sev}")
    if sev == "RED":
        st.error(f"{label}: {text}")
    elif sev == "AMBER":
        st.warning(f"{label}: {text}")
    else:
        st.success(f"{label}: {text}")


def extract_rise_fall(t, i):
    i_low = np.percentile(i, 5)
    i_high = np.percentile(i, 95)
    amp = i_high - i_low
    if amp <= 0:
        return None, None
    lvl10 = i_low + 0.1 * amp
    lvl90 = i_low + 0.9 * amp

    above90 = np.where(i >= lvl90)[0]
    if len(above90) == 0:
        return None, None

    r90_idx = above90[0]
    before_below10 = np.where(i[:r90_idx] <= lvl10)[0]
    tau_r = float(t[r90_idx] - t[before_below10[-1]]) if len(before_below10) > 0 else None

    f90_idx = above90[-1]
    after_below10 = np.where(i[f90_idx:] <= lvl10)[0]
    tau_f = float(t[f90_idx + after_below10[0]] - t[f90_idx]) if len(after_below10) > 0 else None
    return tau_r, tau_f


# --- SIDEBAR & LANGUAGE SWITCHER ---
with st.sidebar:
    lang = st.selectbox(
        "Language / 語言 / 语言",
        options=["en", "zh-TW", "zh-CN"],
        format_func=lambda code: LANG_NAMES[code],
        index=0,
        key="ui_lang",
    )
    st.markdown("---")
    st.header(tr(lang, "sb_header"))
    device_id = st.text_input(tr(lang, "device_id"), value="CCPS-MoS2-Dev01", key="device_id")
    area_um2 = st.number_input(tr(lang, "area_um2"), min_value=0.1, value=100.0, step=10.0, key="area_um2")
    area_cm2 = area_um2 * 1e-8
    wavelength_nm = st.number_input(
        tr(lang, "wavelength_nm"), min_value=200.0, max_value=3000.0, value=405.0, step=5.0, key="wavelength_nm"
    )
    i_dark_a = st.number_input(tr(lang, "i_dark_a"), value=4.0e-13, format="%.2e", key="i_dark_a")
    op_freq_hz = st.number_input(tr(lang, "op_freq_hz"), min_value=0.01, value=1.0, format="%.2f", key="op_freq_hz")

    st.markdown(f"**{tr(lang, 'power_mode_header')}**")
    power_mode = st.radio(
        tr(lang, "power_mode_label"),
        options=["direct", "spot"],
        format_func=lambda code: tr(lang, "power_direct") if code == "direct" else tr(lang, "power_spot"),
        index=0,
        key="power_mode",
    )
    spot_diameter_um = 20.0
    if power_mode == "spot":
        spot_diameter_um = st.number_input(
            tr(lang, "spot_diam"), min_value=0.5, value=20.0, step=1.0, key="spot_diam"
        )

    sweep_rate_vs = st.number_input(
        tr(lang, "sweep_rate"), min_value=0.0, value=0.0, step=0.01, key="sweep_rate"
    )
    electrode_notes = st.text_input(tr(lang, "electrode_notes"), value="", key="electrode_notes")
    st.markdown("---")
    st.caption(tr(lang, "benchmarks_caption"))

st.title(tr(lang, "app_title"))
st.caption(tr(lang, "app_caption"))

findings = []
summary_rows = []
raman_rows = []

tab1, tab2, tab3, tab4 = st.tabs([
    tr(lang, "tab1"),
    tr(lang, "tab2"),
    tr(lang, "tab3"),
    tr(lang, "tab4"),
])

# --- TAB 1: Power-dependent Iph + Noise PSD ---
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        pwr_file = st.file_uploader(tr(lang, "pwr_upload"), type="csv", key="pwr")
        st.download_button(
            tr(lang, "dl_demo_pwr"),
            data=df_to_csv_bytes(make_demo_power()),
            file_name="demo_power_iph.csv",
            mime="text/csv",
            key="dl_demo_pwr",
        )
    with c2:
        noise_file = st.file_uploader(tr(lang, "noise_upload"), type="csv", key="noise")
        st.download_button(
            tr(lang, "dl_demo_noise"),
            data=df_to_csv_bytes(make_demo_noise()),
            file_name="demo_noise_psd.csv",
            mime="text/csv",
            key="dl_demo_noise",
        )

    df_pwr = read_csv_clean(pwr_file, ["power_uw", "iph_a"], lang) if pwr_file else make_demo_power()
    df_noise = read_csv_clean(noise_file, ["freq_hz", "noise_a_per_rthz"], lang) if noise_file else make_demo_noise()

    if pwr_file is None:
        suffix = tr(lang, "demo_pwr_spot_suffix") if power_mode == "spot" else ""
        st.info(tr(lang, "demo_pwr_info", suffix=suffix))

    if df_pwr is not None and len(df_pwr) >= 3:
        p_in_w = df_pwr["power_uw"].to_numpy(dtype=float) * 1e-6
        iph = np.abs(df_pwr["iph_a"].to_numpy(dtype=float))
        valid = (p_in_w > 0) & (iph > 0)
        p_in_w, iph = p_in_w[valid], iph[valid]

        if len(p_in_w) >= 3:
            if power_mode == "spot":
                spot_area_um2 = float(np.pi * (spot_diameter_um / 2.0) ** 2)
                spot_area_cm2 = spot_area_um2 * 1e-8
                irradiance_med = float(np.median(p_in_w) / spot_area_cm2)
                if spot_area_um2 >= area_um2:
                    overlap_factor = area_um2 / spot_area_um2
                    p_eff_w = p_in_w * overlap_factor
                    illum_area_cm2 = area_cm2
                    spot_note = tr(
                        lang, "spot_overfilled", a_spot=spot_area_um2, ov=overlap_factor, pd_med=irradiance_med
                    )
                    summary_rows.append(
                        (tr(lang, "sum_overlap"), f"{overlap_factor:.3f}", f"A_spot={spot_area_um2:.1f} um^2 (top-hat)")
                    )
                else:
                    p_eff_w = p_in_w
                    illum_area_cm2 = spot_area_cm2
                    spot_note = tr(lang, "spot_underfilled", a_spot=spot_area_um2, a_dev=area_um2)
                    findings.append((
                        "AMBER",
                        tr(lang, "sec_spot"),
                        tr(lang, "msg_spot_under", a_spot=spot_area_um2, a_dev=area_um2),
                        "Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025)",
                    ))
                    summary_rows.append((tr(lang, "sum_overlap"), "1.000", spot_note))
                st.caption(spot_note + tr(lang, "tophat_suffix"))
            else:
                p_eff_w = p_in_w
                illum_area_cm2 = area_cm2
                summary_rows.append(
                    (tr(lang, "sum_mode"), tr(lang, "mode_direct_val"), tr(lang, "mode_direct_note", a_um2=area_um2))
                )

            alpha, log_c = np.polyfit(np.log10(p_eff_w), np.log10(iph), 1)
            r_vals = iph / p_eff_w
            r_ref = float(np.median(r_vals))
            hc_q_lam = (H * C) / (Q * wavelength_nm * 1e-9)
            eqe_pct = r_ref * hc_q_lam * 100.0
            i_shot = float(np.sqrt(2.0 * Q * abs(i_dark_a)))
            dstar_shot = (r_ref * np.sqrt(illum_area_cm2)) / i_shot if i_shot > 0 else np.nan

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(tr(lang, "m_alpha"), f"{alpha:.2f}")
            m2.metric(tr(lang, "m_r"), f"{r_ref:.2f}")
            m3.metric(tr(lang, "m_eqe"), f"{eqe_pct:.0f}%")
            m4.metric(tr(lang, "m_dstar_shot"), f"{dstar_shot:.2e}")

            summary_rows.append((tr(lang, "sum_alpha"), f"{alpha:.2f}", tr(lang, "sum_alpha_note")))
            summary_rows.append((tr(lang, "sum_r"), f"{r_ref:.2f} A/W", tr(lang, "sum_r_note", wl=wavelength_nm)))
            summary_rows.append((tr(lang, "sum_eqe"), f"{eqe_pct:.0f}%", tr(lang, "sum_eqe_note")))
            summary_rows.append(
                (tr(lang, "sum_dstar_shot"), f"{dstar_shot:.2e} Jones", tr(lang, "sum_dstar_shot_note", idark=i_dark_a))
            )

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.0))
            ax1.loglog(p_eff_w * 1e6, iph, "o", label="Measured Iph")
            p_fit = np.logspace(np.log10(p_eff_w.min()), np.log10(p_eff_w.max()), 50)
            ax1.loglog(p_fit * 1e6, 10 ** (log_c + alpha * np.log10(p_fit)), "--", label=f"Fit alpha={alpha:.2f}")
            ax1.set_xlabel("Effective Power on Device (uW)")
            ax1.set_ylabel("Photocurrent Iph (A)")
            ax1.set_title("Power-Law Response")
            ax1.legend()
            ax1.grid(True, which="both", alpha=0.3)

            if df_noise is not None and len(df_noise) >= 4:
                freq = df_noise["freq_hz"].to_numpy(dtype=float)
                in_vals = df_noise["noise_a_per_rthz"].to_numpy(dtype=float)
                ok = (freq > 0) & (in_vals > 0)
                freq, in_vals = freq[ok], in_vals[ok]
                order = np.argsort(freq)
                freq, in_vals = freq[order], in_vals[order]
                psd = in_vals ** 2

                in_at_f = float(10 ** np.interp(np.log10(op_freq_hz), np.log10(freq), np.log10(in_vals)))
                freq_clamped = (op_freq_hz < freq.min()) or (op_freq_hz > freq.max())
                dstar_meas = (r_ref * np.sqrt(illum_area_cm2)) / in_at_f

                low_mask = freq <= 10.0
                if low_mask.sum() >= 3:
                    gamma = float(-np.polyfit(np.log10(freq[low_mask]), np.log10(psd[low_mask]), 1)[0])
                else:
                    gamma = float(-np.polyfit(np.log10(freq), np.log10(psd), 1)[0])

                ratio = dstar_shot / dstar_meas if dstar_meas > 0 else np.inf
                summary_rows.append(
                    (tr(lang, "sum_dstar_meas"), f"{dstar_meas:.2e} Jones", tr(lang, "sum_dstar_meas_note", f=op_freq_hz))
                )
                summary_rows.append(
                    (tr(lang, "sum_ratio"), f"{ratio:.1f}x", tr(lang, "sum_ratio_note", gamma=gamma))
                )

                ax2.loglog(freq, in_vals, "o-", label="Measured noise i_n")
                ax2.axhline(i_shot, color="red", linestyle="--", label=f"Shot estimate ({i_shot:.1e})")
                ax2.axvline(op_freq_hz, color="gray", linestyle=":", label=f"f={op_freq_hz} Hz")
                ax2.set_xlabel("Frequency (Hz)")
                ax2.set_ylabel("Noise Current (A / sqrt(Hz))")
                ax2.set_title(f"Noise Spectrum (low-f PSD slope gamma={gamma:.2f})")
                ax2.legend(fontsize=8)
                ax2.grid(True, which="both", alpha=0.3)

                if freq_clamped:
                    findings.append((
                        "AMBER",
                        tr(lang, "sec_noise_freq"),
                        tr(lang, "msg_noise_freq", f=op_freq_hz, fmin=freq.min(), fmax=freq.max()),
                        "Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025)",
                    ))

                if gamma > 0.5:
                    msg = tr(lang, "msg_noise_1f", gamma=gamma, dshot=dstar_shot, dmeas=dstar_meas, ratio=ratio)
                    findings.append(("RED", tr(lang, "sec_noise"), msg, "Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025)"))
                elif ratio > 2.0:
                    msg = tr(lang, "msg_noise_over", dshot=dstar_shot, dmeas=dstar_meas, ratio=ratio, f=op_freq_hz)
                    findings.append(("RED", tr(lang, "sec_noise"), msg, "Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025)"))
                else:
                    msg = tr(lang, "msg_noise_ok", dmeas=dstar_meas, ratio=ratio)
                    findings.append(("GREEN", tr(lang, "sec_noise"), msg, "Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025)"))
            else:
                findings.append((
                    "RED",
                    tr(lang, "sec_noise"),
                    tr(lang, "msg_noise_missing"),
                    "Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025)",
                ))
                ax2.text(0.5, 0.5, tr(lang, "no_noise_title"), ha="center", va="center")
                ax2.axis("off")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            if alpha < 0.70:
                findings.append((
                    "RED", tr(lang, "sec_ldr"), tr(lang, "msg_ldr_red", alpha=alpha),
                    "Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025)",
                ))
            elif alpha < 0.90 or alpha > 1.10:
                findings.append((
                    "AMBER", tr(lang, "sec_ldr"), tr(lang, "msg_ldr_amber", alpha=alpha),
                    "Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025)",
                ))
            else:
                findings.append((
                    "GREEN", tr(lang, "sec_ldr"), tr(lang, "msg_ldr_green", alpha=alpha),
                    "Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025)",
                ))

            if eqe_pct > 100.0:
                findings.append((
                    "AMBER", tr(lang, "sec_eqe"), tr(lang, "msg_eqe_gain", eqe=eqe_pct),
                    "Pecunia et al., Nat. Photonics 19(11), 1178-1188 (2025)",
                ))

# --- TAB 2: Dual-Sweep I-V (Cu+ Hysteresis) ---
with tab2:
    u_col, d_col = st.columns([3, 1])
    with u_col:
        iv_file = st.file_uploader(tr(lang, "iv_upload"), type="csv", key="iv")
    with d_col:
        st.write("")
        st.write("")
        st.download_button(
            tr(lang, "dl_demo_iv"),
            data=df_to_csv_bytes(make_demo_iv()),
            file_name="demo_dual_sweep_iv.csv",
            mime="text/csv",
            key="dl_demo_iv",
        )

    df_iv = read_csv_clean(iv_file, ["voltage_v", "i_forward_a", "i_reverse_a"], lang) if iv_file else make_demo_iv()
    if iv_file is None:
        st.info(tr(lang, "demo_iv_info"))

    if df_iv is not None and len(df_iv) >= 3:
        v = df_iv["voltage_v"].to_numpy(dtype=float)
        i_fwd = df_iv["i_forward_a"].to_numpy(dtype=float)
        i_rev = df_iv["i_reverse_a"].to_numpy(dtype=float)
        max_delta = float(np.max(np.abs(i_fwd - i_rev)))
        peak_i = float(max(np.max(np.abs(i_fwd)), np.max(np.abs(i_rev)), 1e-18))
        hyst_pct = (max_delta / peak_i) * 100.0
        v_max = float(np.max(np.abs(v)))

        summary_rows.append((tr(lang, "sum_iv_vmax"), f"{v_max:.2f} V", tr(lang, "sum_iv_vmax_note", sr=sweep_rate_vs)))
        summary_rows.append((tr(lang, "sum_iv_hyst"), f"{hyst_pct:.1f}%", tr(lang, "sum_iv_hyst_note", delta=max_delta)))

        col_plot, col_meta = st.columns([1.35, 1])
        with col_plot:
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.plot(v, i_fwd, "o-", markersize=3, label="Forward sweep")
            ax.plot(v, i_rev, "s--", markersize=3, label="Reverse sweep")
            ax.set_xlabel("Voltage (V)")
            ax.set_ylabel("Current (A)")
            ax.set_title("Dual-Sweep I-V Hysteresis Check")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col_meta:
            st.metric(tr(lang, "m_vmax"), f"{v_max:.2f} V")
            st.metric(tr(lang, "m_hyst_delta"), f"{max_delta:.2e} A")
            st.metric(tr(lang, "m_hyst_rel"), f"{hyst_pct:.1f}%")
            st.caption(tr(lang, "iv_caption"))

        if sweep_rate_vs == 0.0:
            findings.append((
                "RED", tr(lang, "sec_sweep"), tr(lang, "msg_sweep_missing"),
                "CCPS lateral ion-migration protocols (2025-2026)",
            ))
        if v_max > 0.8:
            findings.append((
                "AMBER", tr(lang, "sec_bias"), tr(lang, "msg_bias_high", vmax=v_max),
                "CCPS lateral ion-migration protocols (2025-2026)",
            ))
        if hyst_pct > 15.0:
            findings.append((
                "AMBER", tr(lang, "sec_hyst"), tr(lang, "msg_hyst_high", hyst=hyst_pct),
                "CCPS lateral ion-migration protocols (2025-2026)",
            ))
        else:
            findings.append((
                "GREEN", tr(lang, "sec_hyst"), tr(lang, "msg_hyst_ok", hyst=hyst_pct),
                "CCPS lateral ion-migration protocols (2025-2026)",
            ))

        if not electrode_notes.strip():
            findings.append((
                "AMBER", tr(lang, "sec_zero_bias"), tr(lang, "msg_zero_bias_blank"),
                "Adv. Funct. Mater. 2026 (CCPS room-temp BPVE)",
            ))

# --- TAB 3: Transient Pulse ---
with tab3:
    u_col, d_col = st.columns([3, 1])
    with u_col:
        tr_file = st.file_uploader(tr(lang, "tr_upload"), type="csv", key="tr")
    with d_col:
        st.write("")
        st.write("")
        st.download_button(
            tr(lang, "dl_demo_tr"),
            data=df_to_csv_bytes(make_demo_transient()),
            file_name="demo_transient_pulse.csv",
            mime="text/csv",
            key="dl_demo_tr",
        )

    df_tr = read_csv_clean(tr_file, ["time_s", "current_a"], lang) if tr_file else make_demo_transient()
    if tr_file is None:
        st.info(tr(lang, "demo_tr_info"))

    if df_tr is not None and len(df_tr) >= 10:
        t = df_tr["time_s"].to_numpy(dtype=float)
        i_tr = df_tr["current_a"].to_numpy(dtype=float)
        order = np.argsort(t)
        t, i_tr = t[order], i_tr[order]
        tau_r, tau_f = extract_rise_fall(t, i_tr)

        col_plot, col_meta = st.columns([1.35, 1])
        with col_plot:
            fig, ax = plt.subplots(figsize=(6.0, 3.0))
            ax.plot(t, i_tr, linewidth=1.6)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Current (A)")
            ax.set_title("Transient Photoresponse Pulse")
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with col_meta:
            st.metric(tr(lang, "m_tau_r"), f"{tau_r*1000:.1f} ms" if tau_r is not None else "N/A")
            st.metric(tr(lang, "m_tau_f"), f"{tau_f*1000:.1f} ms" if tau_f is not None else "N/A")
            if tau_r and tau_f and tau_r > 0:
                asym = tau_f / tau_r
                st.metric(tr(lang, "m_asym"), f"{asym:.1f}x")
                summary_rows.append(
                    (tr(lang, "sum_tr"), f"{tau_r*1000:.1f} / {tau_f*1000:.1f} ms", tr(lang, "sum_tr_note", asym=asym))
                )
                if asym > 2.0:
                    findings.append((
                        "AMBER", tr(lang, "sec_tr"),
                        tr(lang, "msg_tr_asym", tf=tau_f * 1000, tr_ms=tau_r * 1000, asym=asym),
                        "Deng et al., ACS Photonics 13(7), 1752-1756 (2026)",
                    ))
                else:
                    findings.append((
                        "GREEN", tr(lang, "sec_tr"),
                        tr(lang, "msg_tr_ok", tr_ms=tau_r * 1000, tf=tau_f * 1000),
                        "Deng et al., ACS Photonics 13(7), 1752-1756 (2026)",
                    ))
            else:
                st.metric(tr(lang, "m_asym"), "N/A")
                findings.append((
                    "AMBER", tr(lang, "sec_tr_parse"), tr(lang, "msg_tr_parse"),
                    "Deng et al., ACS Photonics 13(7), 1752-1756 (2026)",
                ))

# --- TAB 4: 2D-FET Mobility & CCPS Raman Checklist ---
with tab4:
    st.subheader(tr(lang, "fet_header"))
    g1, g2, g3, g4 = st.columns(4)
    w_um = g1.number_input(tr(lang, "w_um"), min_value=0.1, value=4.0, step=0.5, key="w_um")
    l_um = g2.number_input(tr(lang, "l_um"), min_value=0.1, value=10.0, step=0.5, key="l_um")
    c_ox_nf = g3.number_input(
        tr(lang, "c_ox"), min_value=0.1, value=11.5, step=0.5, help=tr(lang, "c_ox_help"), key="c_ox_nf"
    )
    v_ds_v = g4.number_input(
        tr(lang, "v_ds"), min_value=0.001, value=0.10, step=0.05, format="%.3f", key="v_ds_v"
    )

    opt1, opt2 = st.columns(2)
    channel_patterned = opt1.checkbox(tr(lang, "ch_patterned"), value=False, key="channel_patterned")
    smooth_gm = opt2.checkbox(tr(lang, "smooth_gm"), value=False, key="smooth_gm")

    u_col, d_col = st.columns([3, 1])
    with u_col:
        fet_file = st.file_uploader(tr(lang, "fet_upload"), type="csv", key="fet")
    with d_col:
        st.write("")
        st.write("")
        st.download_button(
            tr(lang, "dl_demo_fet"),
            data=df_to_csv_bytes(make_demo_fet()),
            file_name="demo_fet_transfer.csv",
            mime="text/csv",
            key="dl_demo_fet",
        )

    df_fet = (
        read_csv_clean(fet_file, ["vg_v", "id_a"], lang, optional_cols=["id_rev_a"])
        if fet_file else make_demo_fet()
    )
    if fet_file is None:
        st.info(tr(lang, "demo_fet_info"))

    if df_fet is not None and len(df_fet) >= 5:
        df_fet = df_fet.drop_duplicates(subset=["vg_v"]).sort_values("vg_v")
        vg = df_fet["vg_v"].to_numpy(dtype=float)
        id_fwd = df_fet["id_a"].to_numpy(dtype=float)
        id_proc = pd.Series(id_fwd).rolling(3, center=True, min_periods=1).mean().to_numpy() if smooth_gm else id_fwd
        gm = np.abs(np.gradient(id_proc, vg))
        gm_max = float(np.max(gm))
        wl_ratio = w_um / l_um
        mu_fe = (l_um / w_um) * gm_max / ((c_ox_nf * 1e-9) * abs(v_ds_v))
        on_off = float(np.max(np.abs(id_fwd)) / max(np.min(np.abs(id_fwd)), 1e-18))

        f1, f2, f3, f4 = st.columns(4)
        f1.metric(tr(lang, "m_wl"), f"{wl_ratio:.2f}")
        f2.metric(tr(lang, "m_gm"), f"{gm_max:.2e}")
        f3.metric(tr(lang, "m_mu"), f"{mu_fe:.1f}")
        f4.metric(tr(lang, "m_onoff"), f"{on_off:.1e}")

        summary_rows.append((
            tr(lang, "sum_wl"), f"{wl_ratio:.2f}",
            tr(lang, "sum_wl_pat") if channel_patterned else tr(lang, "sum_wl_unpat"),
        ))
        summary_rows.append((tr(lang, "sum_mu"), f"{mu_fe:.1f} cm^2/Vs", tr(lang, "sum_mu_note", gm=gm_max, vds=v_ds_v)))
        summary_rows.append((tr(lang, "sum_onoff"), f"{on_off:.1e}", tr(lang, "sum_onoff_note")))

        has_rev = "id_rev_a" in df_fet.columns and df_fet["id_rev_a"].notna().sum() >= 3
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.0))
        ax1.semilogy(vg, np.maximum(np.abs(id_fwd), 1e-18), label="Forward |I_D|")
        if has_rev:
            rev_mask = df_fet["id_rev_a"].notna().to_numpy()
            ax1.semilogy(
                vg[rev_mask],
                np.maximum(np.abs(df_fet["id_rev_a"].to_numpy(dtype=float)[rev_mask]), 1e-18),
                "--",
                label="Reverse |I_D|",
            )
        ax1.set_xlabel("Gate Voltage V_G (V)")
        ax1.set_ylabel("|I_D| (A)")
        ax1.set_title("Transfer Curve (Log Scale)")
        ax1.legend()
        ax1.grid(True, which="both", alpha=0.3)

        ax2.plot(vg, id_fwd * 1e6, label="Forward I_D (uA)")
        ax2_r = ax2.twinx()
        ax2_r.plot(vg, gm * 1e9, color="tab:orange", linestyle="--", label="g_m (nS)")
        ax2.set_xlabel("Gate Voltage V_G (V)")
        ax2.set_ylabel("Drain Current I_D (uA)")
        ax2_r.set_ylabel("Transconductance g_m (nS)")
        ax2.set_title("Linear I_D and Transconductance g_m")
        ax2.grid(True, alpha=0.3)
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_r.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        if not channel_patterned and wl_ratio < 2.0:
            findings.append((
                "RED", tr(lang, "sec_fringe"), tr(lang, "msg_fringe_red", wl=wl_ratio),
                "Kim et al., ACS Nano 19(41), 36614-36625 (2025)",
            ))
        elif not channel_patterned:
            findings.append((
                "AMBER", tr(lang, "sec_fringe"), tr(lang, "msg_fringe_unpat_wide", wl=wl_ratio),
                "Kim et al., ACS Nano 19(41), 36614-36625 (2025)",
            ))
        elif wl_ratio < 2.0:
            findings.append((
                "AMBER", tr(lang, "sec_fringe"), tr(lang, "msg_fringe_pat_narrow", wl=wl_ratio),
                "Kim et al., ACS Nano 19(41), 36614-36625 (2025)",
            ))
        else:
            findings.append((
                "GREEN", tr(lang, "sec_fringe"), tr(lang, "msg_fringe_ok", wl=wl_ratio),
                "Kim et al., ACS Nano 19(41), 36614-36625 (2025)",
            ))

        if has_rev:
            rev_mask = df_fet["id_rev_a"].notna().to_numpy()
            id_rev_valid = df_fet["id_rev_a"].to_numpy(dtype=float)[rev_mask]
            id_fwd_valid = id_fwd[rev_mask]
            fet_hyst_pct = float(
                np.max(np.abs(id_fwd_valid - id_rev_valid))
                / max(np.max(np.abs(id_fwd_valid)), np.max(np.abs(id_rev_valid)), 1e-18)
                * 100.0
            )
            summary_rows.append((tr(lang, "sum_fet_hyst"), f"{fet_hyst_pct:.1f}%", tr(lang, "sum_fet_hyst_note")))
            if fet_hyst_pct > 10.0:
                findings.append((
                    "AMBER", tr(lang, "sec_fet_hyst"), tr(lang, "msg_fet_hyst_high", hyst=fet_hyst_pct),
                    "Kim et al., ACS Nano 19(41), 36614-36625 (2025)",
                ))
        else:
            findings.append((
                "AMBER", tr(lang, "sec_fet_hyst"), tr(lang, "msg_fet_hyst_missing"),
                "Kim et al., ACS Nano 19(41), 36614-36625 (2025)",
            ))

    st.markdown("---")
    st.subheader(tr(lang, "raman_header"))
    st.caption(tr(lang, "raman_caption"))
    r_cols = st.columns(4)
    matched_n = 0
    entered_n = 0
    for idx, (mode_name, ref_cm) in enumerate(RAMAN_REFS):
        obs_cm = r_cols[idx].number_input(
            tr(lang, "raman_obs_label", mode=mode_name, ref=ref_cm),
            min_value=0.0,
            max_value=2000.0,
            value=0.0,
            step=0.5,
            key=f"raman_{idx}",
        )
        if obs_cm == 0.0:
            raman_rows.append((mode_name, f"{ref_cm:.0f}", tr(lang, "not_recorded"), "N/A", "PENDING"))
        else:
            entered_n += 1
            delta = obs_cm - ref_cm
            abs_d = abs(delta)
            if abs_d <= 5.0:
                status = "GREEN"
                matched_n += 1
            elif abs_d <= 12.0:
                status = "AMBER"
            else:
                status = "RED"
            raman_rows.append((mode_name, f"{ref_cm:.0f}", f"{obs_cm:.1f}", f"{delta:+.1f}", status))

    mos2_raman_note = st.text_input(tr(lang, "mos2_note_label"), value="", key="mos2_raman_note")
    raman_display_rows = [
        (m, r, o, d, tr(lang, f"sev_{st_code}"))
        for m, r, o, d, st_code in raman_rows
    ]
    raman_df = pd.DataFrame(raman_display_rows, columns=tr(lang, "raman_cols"))
    st.dataframe(raman_df, hide_index=True, width="stretch")

    if entered_n == 0:
        findings.append(("AMBER", tr(lang, "sec_raman"), tr(lang, "msg_raman_empty"), "CCPS Raman reference modes"))
    elif any(row[4] == "RED" for row in raman_rows):
        findings.append((
            "RED", tr(lang, "sec_raman"), tr(lang, "msg_raman_red", matched=matched_n, entered=entered_n),
            "CCPS Raman reference modes",
        ))
    elif matched_n == 4:
        findings.append(("GREEN", tr(lang, "sec_raman"), tr(lang, "msg_raman_green"), "CCPS Raman reference modes"))
    else:
        findings.append((
            "AMBER", tr(lang, "sec_raman"), tr(lang, "msg_raman_amber", matched=matched_n, entered=entered_n),
            "CCPS Raman reference modes",
        ))

# --- AUDIT SUMMARY & EXPORT ---
st.markdown("---")
st.header(tr(lang, "sum_header"))

red_n = sum(1 for f in findings if f[0] == "RED")
amb_n = sum(1 for f in findings if f[0] == "AMBER")
grn_n = sum(1 for f in findings if f[0] == "GREEN")
st.write(
    f"**{tr(lang, 'sum_device')}:** `{device_id}` | "
    f"**{tr(lang, 'sev_RED')}:** {red_n} | "
    f"**{tr(lang, 'sev_AMBER')}:** {amb_n} | "
    f"**{tr(lang, 'sev_GREEN')}:** {grn_n}"
)

if summary_rows:
    st.dataframe(
        pd.DataFrame(summary_rows, columns=tr(lang, "sum_metric_cols")),
        hide_index=True,
        width="stretch",
    )

ref_lbl = tr(lang, "ref_label")
for sev, sec, msg, ref in findings:
    render_flag(sev, f"[{sec}] {msg} *({ref_lbl}: {ref})*", lang)

ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in device_id.strip()) or "device"
pmode_str = tr(lang, "power_direct") if power_mode == "direct" else tr(lang, "power_spot")
if power_mode == "spot":
    pmode_str += tr(lang, "rep_spot_suffix", spot=spot_diameter_um)

report_lines = [
    tr(lang, "rep_title", dev=device_id),
    tr(lang, "rep_gen", ts=ts_str),
    tr(lang, "rep_area", a_um2=area_um2, a_cm2=area_cm2),
    tr(lang, "rep_opt", wl=wavelength_nm, idark=i_dark_a, f=op_freq_hz),
    tr(lang, "rep_pmode", mode=pmode_str),
    tr(lang, "rep_iv", sr=sweep_rate_vs, notes=electrode_notes or tr(lang, "not_recorded")),
    tr(
        lang, "rep_fet",
        w=w_um, l=l_um, wl=w_um / l_um, cox=c_ox_nf, vds=v_ds_v,
        pat=tr(lang, "rep_yes") if channel_patterned else tr(lang, "rep_no"),
    ),
    "",
    tr(lang, "rep_summary", red=red_n, amb=amb_n, grn=grn_n),
    "",
    tr(lang, "rep_metrics_hdr"),
    f"| {' | '.join(tr(lang, 'sum_metric_cols'))} |",
    "| :--- | :--- | :--- |",
]
for metric_name, metric_val, metric_note in summary_rows:
    report_lines.append(f"| {metric_name} | {metric_val} | {metric_note} |")

report_lines += ["", tr(lang, "rep_checks_hdr")]
for sev, sec, msg, ref in findings:
    report_lines.append(f"- **[{tr(lang, f'sev_{sev}')}] {sec}:** {msg} ({ref_lbl}: {ref})")

report_lines += [
    "",
    tr(lang, "rep_raman_hdr"),
    f"| {' | '.join(tr(lang, 'raman_cols'))} |",
    "| :--- | :--- | :--- | :--- | :--- |",
]
for mode_name, ref_s, obs_s, del_s, st_code in raman_rows:
    report_lines.append(f"| {mode_name} | {ref_s} | {obs_s} | {del_s} | {tr(lang, f'sev_{st_code}')} |")
if mos2_raman_note.strip():
    report_lines.append(tr(lang, "rep_mos2_note", note=mos2_raman_note.strip()))

report_md = "\n".join(report_lines)
st.download_button(
    label=tr(lang, "dl_report"),
    data=report_md,
    file_name=f"{safe_id}_{lang}_audit_report.md",
    mime="text/markdown",
    key="dl_report_md",
)
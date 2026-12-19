import streamlit as st
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
import pickle
import os

# Global Constants
G = 32.2 
KINEMATIC_VISCOSITY = 1.22e-5 
DB_FILE = "wwtp_projects.pkl" 

# ==========================================
# DATABASE MANAGEMENT
# ==========================================
def load_database():
    if os.path.exists(DB_FILE):
        try:
            # Only load trusted local project files created by this app.
            with open(DB_FILE, "rb") as f:
                data = pickle.load(f)
            if isinstance(data, dict) and len(data) > 0:
                return data
        except (pickle.UnpicklingError, EOFError, OSError, AttributeError, ValueError):
            st.warning(f"Could not read '{DB_FILE}'. Starting with a fresh Default Project.")
    return {"Default Project": []}

def save_database(db):
    with open(DB_FILE, "wb") as f:
        pickle.dump(db, f)

# Initialize Database State
if 'db' not in st.session_state:
    st.session_state['db'] = load_database()

if 'current_project' not in st.session_state:
    st.session_state['current_project'] = list(st.session_state['db'].keys())[0]

st.session_state['system'] = st.session_state['db'][st.session_state['current_project']]


# ==========================================
# BACKEND: The Data Model & Math Engine
# ==========================================

def _solve_villemonte_head(h_free, h2, exponent=1.5):
    """Solve Villemonte (1947) submerged weir/flume upstream head h1 > h2.

    Q_sub / Q_free = (1 - (h2 / h1)^n)^0.385  =>  h1^n * (1 - (h2 / h1)^n)^0.385 = h_free^n.
    """
    if h_free <= 0.0:
        return max(h2, 0.0)
    if h2 <= 0.0:
        return h_free
    target = h_free ** exponent
    def rhs(h1):
        return (h1 ** exponent) * ((1.0 - (h2 / h1) ** exponent) ** 0.385)
    lo = h2
    span = max(h_free, h2 * 0.1, 1e-6)
    hi = h2 + span
    for _ in range(60):
        if rhs(hi) >= target:
            break
        span *= 2.0
        hi = h2 + span
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if rhs(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class RectangularWeir:
    def __init__(self, name, crest_length, crest_elevation, floor_elevation):
        if crest_length <= 0:
            raise ValueError("Crest length must be greater than 0.")
        self.name = name
        self.L = crest_length
        self.crest_elev = crest_elevation
        self.floor_elev = floor_elevation

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        actual_wse = []
        is_submerged = []
        tw_iter = tailwater_array if tailwater_array is not None else [None] * len(flow_array_cfs)
        for Q, tw in zip(flow_array_cfs, tw_iter):
            if Q <= 0.0:
                actual_wse.append(max(self.crest_elev, tw) if tw is not None else self.crest_elev)
                is_submerged.append("Zero Flow")
                continue
            h_free = (Q / (3.33 * self.L)) ** (2.0 / 3.0)
            if tw is not None and tw > self.crest_elev:
                h2 = tw - self.crest_elev
                h1 = _solve_villemonte_head(h_free, h2, exponent=1.5)
                actual_wse.append(self.crest_elev + h1)
                is_submerged.append("Yes")
            else:
                actual_wse.append(self.crest_elev + h_free)
                is_submerged.append("No")
        actual_wse = np.array(actual_wse, dtype=float)
        return actual_wse, actual_wse, is_submerged


class RectangularChannel:
    def __init__(self, name, length, width, inv_up, inv_down, n_val):
        if length <= 0:
            raise ValueError("Channel length must be greater than 0.")
        if width <= 0:
            raise ValueError("Channel width must be greater than 0.")
        if n_val <= 0:
            raise ValueError("Manning's n must be greater than 0.")
        self.name = name
        self.L = length
        self.b = width
        self.inv_up = inv_up
        self.inv_down = inv_down
        self.n = n_val
        self.raw_slope = (self.inv_up - self.inv_down) / self.L
        self.S = self.raw_slope if self.raw_slope > 0 else 0.0

    def _calc_manning_flow(self, y):
        if y <= 0 or self.S <= 0:
            return 0.0
        area = self.b * y
        perimeter = self.b + (2.0 * y)
        R = area / perimeter
        return (1.49 / self.n) * area * (R ** (2.0 / 3.0)) * math.sqrt(self.S)

    def _calc_friction_slope(self, Q, y):
        if Q <= 0 or y <= 0:
            return 0.0
        area = self.b * y
        perimeter = self.b + (2.0 * y)
        R = area / perimeter
        return ((Q * self.n) / (1.49 * area * (R ** (2.0 / 3.0)))) ** 2

    def _solve_normal_depth(self, Q):
        if Q <= 0 or self.S <= 0:
            return 0.0
        y_min = 0.0
        y_max = 10.0
        while self._calc_manning_flow(y_max) < Q and y_max < 1e6:
            y_max *= 2.0
        for _ in range(70):
            y_mid = 0.5 * (y_min + y_max)
            if self._calc_manning_flow(y_mid) < Q:
                y_min = y_mid
            else:
                y_max = y_mid
        return 0.5 * (y_min + y_max)

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        hgl_up_list, hgl_down_list, status_list = [], [], []
        tw_iter = tailwater_array if tailwater_array is not None else [None] * len(flow_array_cfs)

        for Q, tw in zip(flow_array_cfs, tw_iter):
            if Q <= 0.0:
                h_d = max(self.inv_down, tw) if tw is not None else self.inv_down
                h_u = max(self.inv_up, tw) if tw is not None else self.inv_up
                status = "Zero Flow"
            elif self.raw_slope <= 0.0:
                y_c = ((Q ** 2) / (G * (self.b ** 2))) ** (1.0 / 3.0)
                h_d = max(tw, self.inv_down + y_c) if tw is not None else self.inv_down + y_c
                y_dn = max(h_d - self.inv_down, y_c)
                h_u_est = h_d
                for _ in range(6):
                    y_up_est = max(h_u_est - self.inv_up, y_c)
                    y_avg = 0.5 * (y_dn + y_up_est)
                    hl = self._calc_friction_slope(Q, y_avg) * self.L
                    h_u_est = h_d + hl
                h_u = max(h_d, h_u_est)
                status = "Yes (Adverse)" if self.raw_slope < 0.0 else "Yes (Flat)"
            else:
                y_n = self._solve_normal_depth(Q)
                y_c = ((Q ** 2) / (G * (self.b ** 2))) ** (1.0 / 3.0)
                free_h_u = self.inv_up + y_n
                free_h_d = self.inv_down + y_n
                if tw is not None and tw > free_h_d:
                    h_d = tw
                    y_dn = max(tw - self.inv_down, y_c)
                    if tw >= free_h_u:
                        h_u_est = tw
                        for _ in range(6):
                            y_up_est = max(h_u_est - self.inv_up, y_c)
                            y_avg = 0.5 * (y_dn + y_up_est)
                            hl = self._calc_friction_slope(Q, y_avg) * self.L
                            h_u_est = tw + hl
                        h_u = max(tw, h_u_est)
                    else:
                        hl = self._calc_friction_slope(Q, y_dn) * self.L
                        h_u = max(free_h_u, tw + hl)
                    status = "Yes"
                else:
                    h_u = free_h_u
                    h_d = free_h_d
                    status = "No"
            hgl_up_list.append(h_u)
            hgl_down_list.append(h_d)
            status_list.append(status)

        return np.array(hgl_up_list, dtype=float), np.array(hgl_down_list, dtype=float), status_list


class HybridGravityPipe:
    MAX_GRAVITY_YD = 0.9382  # Peak open-channel Manning capacity for a circular pipe

    def __init__(self, name, length, diameter, inv_up, inv_down, n_val, roughness, k_minor):
        if length <= 0:
            raise ValueError("Pipe length must be greater than 0.")
        if diameter <= 0:
            raise ValueError("Pipe diameter must be greater than 0.")
        if n_val <= 0:
            raise ValueError("Manning's n must be greater than 0.")
        if roughness < 0:
            raise ValueError("Pipe roughness must be >= 0.")
        if k_minor < 0:
            raise ValueError("Minor loss coefficient K must be >= 0.")
        self.name = name
        self.L = length
        self.D = diameter
        self.inv_up = inv_up
        self.inv_down = inv_down
        self.n = n_val
        self.roughness = roughness
        self.k_minor = k_minor
        self.raw_slope = (self.inv_up - self.inv_down) / self.L
        self.S = self.raw_slope if self.raw_slope > 0 else 0.0
        self.area = math.pi * (self.D / 2.0) ** 2

    def _circular_geom(self, y):
        y_clamped = min(max(y, 1e-6), self.D * 0.9999)
        r = self.D / 2.0
        cos_arg = min(max(1.0 - (y_clamped / r), -1.0), 1.0)
        theta = 2.0 * math.acos(cos_arg)
        area = (r ** 2 / 2.0) * (theta - math.sin(theta))
        perimeter = r * theta
        return area, perimeter, area / perimeter

    def _calc_manning_flow(self, y):
        if y <= 0 or self.S <= 0:
            return 0.0
        area, _, R = self._circular_geom(y)
        return (1.49 / self.n) * area * (R ** (2.0 / 3.0)) * math.sqrt(self.S)

    def _calc_friction_slope(self, Q, y):
        if Q <= 0 or y <= 0:
            return 0.0
        area, _, R = self._circular_geom(y)
        return ((Q * self.n) / (1.49 * area * (R ** (2.0 / 3.0)))) ** 2

    def _swamee_jain(self, Re):
        return 0.25 / (math.log10((self.roughness / (3.7 * self.D)) + (5.74 / (Re ** 0.9)))) ** 2

    def _calc_friction_factor(self, Re):
        if Re <= 2300.0:
            return 64.0 / max(Re, 1e-12)
        if Re >= 4000.0:
            return self._swamee_jain(Re)
        f_lam = 64.0 / 2300.0
        f_turb = self._swamee_jain(4000.0)
        t = (Re - 2300.0) / (4000.0 - 2300.0)
        return f_lam + t * (f_turb - f_lam)

    def _pressure_headloss(self, Q):
        if Q <= 0.0:
            return 0.0
        velocity = Q / self.area
        Re = (velocity * self.D) / KINEMATIC_VISCOSITY
        f = self._calc_friction_factor(Re)
        return (f * (self.L / self.D) + self.k_minor) * ((velocity ** 2) / (2.0 * G))

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        hgl_up_array, hgl_down_array, surcharged_status = [], [], []
        q_max_gravity = self._calc_manning_flow(self.D * self.MAX_GRAVITY_YD) if self.raw_slope > 0 else 0.0
        q_full_crown = self._calc_manning_flow(self.D * 0.9999) if self.raw_slope > 0 else 0.0
        tw_iter = tailwater_array if tailwater_array is not None else [None] * len(flow_array_cfs)

        for Q, tw in zip(flow_array_cfs, tw_iter):
            if Q <= 0.0:
                hgl_down = max(self.inv_down, tw) if tw is not None else self.inv_down
                hgl_up = max(self.inv_up, tw) if tw is not None else self.inv_up
                surcharged_status.append("Zero Flow")
            elif self.raw_slope <= 0.0:
                headloss = self._pressure_headloss(Q)
                hgl_down = max(self.inv_down + self.D, tw) if tw is not None else self.inv_down + self.D
                hgl_up = hgl_down + headloss
                surcharged_status.append("Yes (Adverse)" if self.raw_slope < 0.0 else "Yes (Flat)")
            elif Q > q_max_gravity:
                headloss = self._pressure_headloss(Q)
                hgl_down = max(self.inv_down + self.D, tw) if tw is not None else self.inv_down + self.D
                hgl_up = hgl_down + headloss
                surcharged_status.append("Yes (Press)")
            elif tw is not None and tw >= self.inv_down + self.D:
                headloss = self._pressure_headloss(Q)
                hgl_down = tw
                hgl_up = tw + headloss
                surcharged_status.append("Yes (Sub)")
            else:
                y_min, y_max = 0.0, self.D * self.MAX_GRAVITY_YD
                for _ in range(60):
                    y_guess = 0.5 * (y_min + y_max)
                    if self._calc_manning_flow(y_guess) < Q:
                        y_min = y_guess
                    else:
                        y_max = y_guess
                y_guess = 0.5 * (y_min + y_max)
                free_hgl_down = self.inv_down + y_guess
                free_hgl_up = self.inv_up + y_guess
                if tw is not None and tw > free_hgl_down:
                    hgl_down = tw
                    y_dn = min(tw - self.inv_down, self.D)
                    y_up_est = min(max(tw - self.inv_up, y_guess), self.D)
                    y_avg = 0.5 * (y_dn + y_up_est)
                    hl = self._calc_friction_slope(Q, y_avg) * self.L
                    hgl_up = max(tw, tw + hl) if tw >= free_hgl_up else max(free_hgl_up, tw + hl)
                    surcharged_status.append("Yes (Sub)")
                else:
                    hgl_down = free_hgl_down
                    hgl_up = free_hgl_up
                    surcharged_status.append("No (Near Full)" if Q > q_full_crown else "No")

            hgl_down_array.append(hgl_down)
            hgl_up_array.append(hgl_up)

        return np.array(hgl_up_array, dtype=float), np.array(hgl_down_array, dtype=float), surcharged_status


class PowerLawFlume:
    def __init__(self, name, length, C, n_exp, inv_up, inv_down):
        if length <= 0:
            raise ValueError("Flume length must be greater than 0.")
        if C <= 0:
            raise ValueError("Flume coefficient C must be greater than 0.")
        if n_exp <= 0:
            raise ValueError("Flume exponent n must be greater than 0.")
        self.name = name
        self.L = length
        self.C = C
        self.n_exp = n_exp
        self.inv_up = inv_up
        self.inv_down = inv_down

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        actual_wse = []
        is_submerged = []
        tw_iter = tailwater_array if tailwater_array is not None else [None] * len(flow_array_cfs)
        for Q, tw in zip(flow_array_cfs, tw_iter):
            if Q <= 0.0:
                actual_wse.append(max(self.inv_up, tw) if tw is not None else self.inv_up)
                is_submerged.append("Zero Flow")
                continue
            h_free = (Q / self.C) ** (1.0 / self.n_exp)
            if tw is not None and tw > self.inv_up:
                h2 = tw - self.inv_up
                h1 = _solve_villemonte_head(h_free, h2, exponent=self.n_exp)
                actual_wse.append(self.inv_up + h1)
                is_submerged.append("Yes")
            else:
                actual_wse.append(self.inv_up + h_free)
                is_submerged.append("No")
        d_hgl = tailwater_array if tailwater_array is not None else np.array([self.inv_down] * len(flow_array_cfs))
        return np.array(actual_wse, dtype=float), np.array(d_hgl, dtype=float), is_submerged


class FixedHeadlossNode:
    def __init__(self, name, length, hl_adwf, hl_awwf, hl_phwwf, hl_pif, inv_up, inv_down):
        if length < 0:
            raise ValueError("Structure length must be >= 0.")
        self.name = name
        self.L = length
        self.hl_array = np.array([hl_adwf, hl_awwf, hl_phwwf, hl_pif], dtype=float)
        self.inv_up = inv_up
        self.inv_down = inv_down

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        if tailwater_array is None:
            tailwater_array = np.array([self.inv_down] * len(flow_array_cfs), dtype=float)
        hgl_up = np.maximum(tailwater_array + self.hl_array, self.inv_up)
        return hgl_up, tailwater_array, ["N/A"] * len(flow_array_cfs)


class PumpStation:
    def __init__(self, name, h0, q_d_mgd, h_d, inv_wet_well, inv_discharge):
        if q_d_mgd <= 0:
            raise ValueError("Pump design flow must be greater than 0 MGD.")
        self.name = name
        self.h0 = h0
        self.q_d_cfs = q_d_mgd * 1.5472
        self.h_d = h_d
        self.inv_wet_well = inv_wet_well
        self.inv_discharge = inv_discharge
        self.B = (self.h0 - self.h_d) / (self.q_d_cfs ** 2)
        self.L = 0

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        if tailwater_array is None:
            tailwater_array = np.array([self.inv_discharge] * len(flow_array_cfs), dtype=float)
        wet_well_list = []
        status = []
        inverted_curve = self.h_d > self.h0
        for Q, tw in zip(flow_array_cfs, tailwater_array):
            flags = []
            if inverted_curve:
                flags.append("Invalid Curve (h_d > h0)")
            raw_tdh = self.h0 - (self.B * (Q ** 2))
            if raw_tdh < 0.0:
                tdh = 0.0
                flags.append("Pump Overrun! (TDH < 0)")
            else:
                tdh = raw_tdh
            ww = tw - tdh
            if ww < self.inv_wet_well:
                ww = self.inv_wet_well
                flags.append("Low WW / Dry Floor!")
            wet_well_list.append(ww)
            status.append(" | ".join(flags) if flags else "OK")
        return np.array(wet_well_list, dtype=float), np.array(tailwater_array, dtype=float), status

class FlowModifier:
    def __init__(self, name, pct_downstream, inv_up, inv_down):
        self.name = name
        self.pct = pct_downstream
        self.inv_up = inv_up
        self.inv_down = inv_down
        self.L = 0 

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        if tailwater_array is None: tailwater_array = np.array([self.inv_down] * 4)
        return tailwater_array, tailwater_array, [f"{self.pct}% Flow"] * 4

# ==========================================
# FRONTEND: The Dynamic Streamlit UI
# ==========================================
st.set_page_config(page_title="Dynamic WWTP Calculator", layout="wide")

# --- PROJECT MANAGER SIDEBAR ---
st.sidebar.markdown("### 📂 Project Manager")

selected_project = st.sidebar.selectbox(
    "Active Project", 
    options=list(st.session_state['db'].keys()),
    index=list(st.session_state['db'].keys()).index(st.session_state['current_project'])
)

if selected_project != st.session_state['current_project']:
    st.session_state['current_project'] = selected_project
    st.session_state['system'] = st.session_state['db'][selected_project]
    st.rerun()

with st.sidebar.expander("➕ Create New Project", expanded=False):
    new_proj_name = st.text_input("New Project Name", "Zimmerman WWTP")
    if st.button("Create & Switch"):
        if new_proj_name not in st.session_state['db']:
            st.session_state['db'][new_proj_name] = [] 
            st.session_state['current_project'] = new_proj_name
            st.session_state['system'] = st.session_state['db'][new_proj_name]
            save_database(st.session_state['db']) 
            st.rerun()
        else:
            st.error("Project name already exists!")

st.sidebar.markdown("---")
# --- GLOBAL INPUTS ---
st.sidebar.markdown("### 🌊 Global Flow Criteria (MGD)")
adwf = st.sidebar.number_input("ADWF", value=2.0, min_value=0.0, step=0.5)
awwf = st.sidebar.number_input("AWWF", value=4.0, min_value=0.0, step=0.5)
phwwf = st.sidebar.number_input("PHWWF", value=6.0, min_value=0.0, step=0.5)
pif = st.sidebar.number_input("PIF", value=8.0, min_value=0.0, step=0.5)

flow_mgd = np.array([adwf, awwf, phwwf, pif])
flow_cfs = flow_mgd * 1.5472

st.title(f"🛠️ {st.session_state['current_project']} - Hydraulic Model")
st.markdown("Build your system **Downstream to Upstream**.")
st.markdown("---")

def get_attr(obj, possible_attrs, default="N/A"):
    for attr in possible_attrs:
        if hasattr(obj, attr): return getattr(obj, attr)
    return default

def is_duplicate_name(candidate_name, ignore_idx=None):
    cleaned = candidate_name.strip()
    for idx, el in enumerate(st.session_state['system']):
        if ignore_idx is not None and idx == ignore_idx:
            continue
        if el.name.strip() == cleaned:
            return True
    return False

def insert_element(new_element, loc_string):
    if not new_element.name.strip():
        st.error("Element name cannot be blank.")
        return False
    if is_duplicate_name(new_element.name):
        st.error(f"Element name '{new_element.name}' already exists. Please choose a unique name.")
        return False
    if loc_string == "Upstream End (Default)":
        st.session_state['system'].append(new_element)
    elif loc_string == "New Downstream Outfall (Index 0)":
        st.session_state['system'].insert(0, new_element)
    else:
        target_name = loc_string.replace("Insert directly Upstream of ", "")
        for idx, el in enumerate(st.session_state['system']):
            if el.name == target_name:
                st.session_state['system'].insert(idx + 1, new_element)
                break
    save_database(st.session_state['db'])
    return True

# 2. System Builder Area
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Add Element")
    
    insert_options = ["Upstream End (Default)", "New Downstream Outfall (Index 0)"]
    for el in st.session_state['system']: insert_options.append(f"Insert directly Upstream of {el.name}")
    insert_loc = st.selectbox("Insert Location", insert_options)
    
    element_options = [
        "Hybrid Gravity Pipe", "Rectangular Channel", "Rectangular Weir", 
        "Power Law Flume", "Fixed Headloss Node", "Pump Station", "Flow Modifier (Split/RAS)"
    ]
    element_type = st.selectbox("Select Element Type", element_options)
    name = st.text_input("Element Name", f"Element {len(st.session_state['system']) + 1}")
    
    if element_type == "Hybrid Gravity Pipe":
        L = st.number_input("Length (ft)", value=100.0, min_value=0.01)
        D = st.number_input("Diameter (ft)", value=2.0, min_value=0.01)
        inv_up = st.number_input("Upstream Invert (ft)", value=98.0)
        inv_down = st.number_input("Downstream Invert (ft)", value=97.0)
        if inv_up <= inv_down:
            st.warning("Flat or adverse slope: pipe will be solved under full-pipe friction headloss.")
        if st.button("Add Pipe"):
            if insert_element(HybridGravityPipe(name, L, D, inv_up, inv_down, 0.013, 0.003, 1.5), insert_loc):
                st.rerun()
    elif element_type == "Rectangular Channel":
        L_c = st.number_input("Length (ft)", value=50.0, min_value=0.01)
        W_c = st.number_input("Width (ft)", value=4.0, min_value=0.01)
        inv_up_c = st.number_input("Upstream Invert (ft)", value=99.0)
        inv_down_c = st.number_input("Downstream Invert (ft)", value=98.5)
        if inv_up_c <= inv_down_c:
            st.warning("Flat or adverse slope: channel will be solved via downstream-controlled friction loss.")
        if st.button("Add Channel"):
            if insert_element(RectangularChannel(name, L_c, W_c, inv_up_c, inv_down_c, 0.013), insert_loc):
                st.rerun()
    elif element_type == "Rectangular Weir":
        L_w = st.number_input("Crest Length (ft)", value=5.0, min_value=0.01)
        crest = st.number_input("Crest Elevation (ft)", value=100.0)
        floor = st.number_input("Floor Elevation (ft)", value=90.0)
        if st.button("Add Weir"):
            if insert_element(RectangularWeir(name, L_w, crest, floor), insert_loc):
                st.rerun()
    elif element_type == "Power Law Flume":
        L_f = st.number_input("Structure Length (ft)", value=10.0, min_value=0.01)
        C_val = st.number_input("Coefficient (C)", value=4.0, min_value=0.001, step=0.1)
        n_val = st.number_input("Exponent (n)", value=1.522, min_value=0.001, step=0.01, format="%.3f")
        inv_up_f = st.number_input("Throat Invert (ft)", value=95.0)
        inv_down_f = st.number_input("Downstream Invert (ft)", value=94.5)
        if st.button("Add Flume"):
            if insert_element(PowerLawFlume(name, L_f, C_val, n_val, inv_up_f, inv_down_f), insert_loc):
                st.rerun()
    elif element_type == "Fixed Headloss Node":
        L_n = st.number_input("Structure Length (ft)", value=10.0, min_value=0.0)
        hl_1 = st.number_input("ADWF Headloss (ft)", value=0.1, min_value=0.0, step=0.05)
        hl_2 = st.number_input("AWWF Headloss (ft)", value=0.2, min_value=0.0, step=0.05)
        hl_3 = st.number_input("PHWWF Headloss (ft)", value=0.35, min_value=0.0, step=0.05)
        hl_4 = st.number_input("PIF Headloss (ft)", value=0.6, min_value=0.0, step=0.05)
        inv_up_n = st.number_input("Upstream Invert (ft)", value=95.0)
        inv_down_n = st.number_input("Downstream Invert (ft)", value=94.5)
        if st.button("Add Headloss Node"):
            if insert_element(FixedHeadlossNode(name, L_n, hl_1, hl_2, hl_3, hl_4, inv_up_n, inv_down_n), insert_loc):
                st.rerun()
    elif element_type == "Pump Station":
        h0 = st.number_input("Shutoff Head (ft)", value=60.0, min_value=0.0)
        q_d = st.number_input("Design Flow (MGD)", value=5.0, min_value=0.001)
        h_d = st.number_input("Design Head (ft)", value=40.0, min_value=0.0)
        inv_ww = st.number_input("Wet Well Invert (ft)", value=80.0)
        inv_dis = st.number_input("Discharge Invert (ft)", value=105.0)
        if st.button("Add Pump Station"):
            if h_d > h0:
                st.error("Design head must be <= shutoff head.")
            elif insert_element(PumpStation(name, h0, q_d, h_d, inv_ww, inv_dis), insert_loc):
                st.rerun()
    elif element_type == "Flow Modifier (Split/RAS)":
        pct = st.number_input("Multiplier to Downstream Elements (%)", value=150.0, min_value=0.0)
        inv_up_s = st.number_input("Upstream Invert (ft)", value=100.0)
        inv_down_s = st.number_input("Downstream Invert (ft)", value=99.5)
        if st.button("Add Flow Modifier"):
            if insert_element(FlowModifier(name, pct, inv_up_s, inv_down_s), insert_loc):
                st.rerun()

    # ==========================================
    # ENHANCED EDIT MODULE 
    # ==========================================
    if len(st.session_state['system']) > 0:
        st.markdown("---")
        with st.expander("✏️ Edit or Delete Any Element", expanded=False):
            edit_idx = st.selectbox(
                "Select Element to Edit/Delete", 
                options=range(len(st.session_state['system'])),
                format_func=lambda i: f"{i+1}. {st.session_state['system'][i].name} ({type(st.session_state['system'][i]).__name__})"
            )
            target = st.session_state['system'][edit_idx]
            el_type = type(target).__name__
            
            with st.form(key=f"edit_form_{edit_idx}"):
                st.markdown(f"**Editing: {target.name}**")
                new_name = st.text_input("Name", value=target.name)
                
                if el_type == "HybridGravityPipe":
                    new_L = st.number_input("Length (ft)", value=float(target.L), min_value=0.01)
                    new_D = st.number_input("Diameter (ft)", value=float(target.D), min_value=0.01)
                    new_inv_up = st.number_input("U/S Invert (ft)", value=float(target.inv_up))
                    new_inv_down = st.number_input("D/S Invert (ft)", value=float(target.inv_down))
                    new_n = st.number_input("Manning's n", value=float(target.n), min_value=0.001, format="%.3f")
                    new_roughness = st.number_input("Roughness (ft)", value=float(target.roughness), min_value=0.0, format="%.4f")
                    new_k_minor = st.number_input("Minor Loss K", value=float(target.k_minor), min_value=0.0, format="%.2f")
                elif el_type == "RectangularChannel":
                    new_L = st.number_input("Length (ft)", value=float(target.L), min_value=0.01)
                    new_W = st.number_input("Width (ft)", value=float(target.b), min_value=0.01)
                    new_inv_up = st.number_input("U/S Invert (ft)", value=float(target.inv_up))
                    new_inv_down = st.number_input("D/S Invert (ft)", value=float(target.inv_down))
                    new_n = st.number_input("Manning's n", value=float(target.n), min_value=0.001, format="%.3f")
                elif el_type == "RectangularWeir":
                    new_L = st.number_input("Crest Length (ft)", value=float(target.L), min_value=0.01)
                    new_crest = st.number_input("Crest Elev (ft)", value=float(target.crest_elev))
                    new_floor = st.number_input("Floor Elev (ft)", value=float(target.floor_elev))
                elif el_type == "PowerLawFlume":
                    new_L = st.number_input("Length (ft)", value=float(target.L), min_value=0.01)
                    new_C = st.number_input("Coefficient (C)", value=float(target.C), min_value=0.001)
                    new_n_exp = st.number_input("Exponent (n)", value=float(target.n_exp), min_value=0.001, format="%.3f")
                    new_inv_up = st.number_input("Throat Invert (ft)", value=float(target.inv_up))
                    new_inv_down = st.number_input("D/S Invert (ft)", value=float(target.inv_down))
                elif el_type == "FixedHeadlossNode":
                    new_L = st.number_input("Length (ft)", value=float(target.L), min_value=0.0)
                    new_hl_1 = st.number_input("ADWF Headloss (ft)", value=float(target.hl_array[0]), min_value=0.0, step=0.05)
                    new_hl_2 = st.number_input("AWWF Headloss (ft)", value=float(target.hl_array[1]), min_value=0.0, step=0.05)
                    new_hl_3 = st.number_input("PHWWF Headloss (ft)", value=float(target.hl_array[2]), min_value=0.0, step=0.05)
                    new_hl_4 = st.number_input("PIF Headloss (ft)", value=float(target.hl_array[3]), min_value=0.0, step=0.05)
                    new_inv_up = st.number_input("U/S Invert (ft)", value=float(target.inv_up))
                    new_inv_down = st.number_input("D/S Invert (ft)", value=float(target.inv_down))
                elif el_type == "PumpStation":
                    new_h0 = st.number_input("Shutoff Head (ft)", value=float(target.h0), min_value=0.0)
                    new_q_d = st.number_input("Design Flow (MGD)", value=float(target.q_d_cfs / 1.5472), min_value=0.001)
                    new_h_d = st.number_input("Design Head (ft)", value=float(target.h_d), min_value=0.0)
                    new_inv_ww = st.number_input("Wet Well Invert (ft)", value=float(target.inv_wet_well))
                    new_inv_dis = st.number_input("Discharge Invert (ft)", value=float(target.inv_discharge))
                elif el_type == "FlowModifier":
                    new_pct = st.number_input("Multiplier %", value=float(target.pct), min_value=0.0)
                    new_inv_up = st.number_input("U/S Invert (ft)", value=float(target.inv_up))
                    new_inv_down = st.number_input("D/S Invert (ft)", value=float(target.inv_down))

                c_save, c_del = st.columns(2)
                with c_save: save_clicked = st.form_submit_button("💾 Save Changes")
                with c_del: del_clicked = st.form_submit_button("🗑️ Delete Element")

                if save_clicked:
                    if not new_name.strip():
                        st.error("Element name cannot be blank.")
                    elif is_duplicate_name(new_name, ignore_idx=edit_idx):
                        st.error(f"Element name '{new_name}' already exists. Please choose a unique name.")
                    elif el_type == "PumpStation" and new_h_d > new_h0:
                        st.error("Design head must be <= shutoff head.")
                    else:
                        if el_type == "HybridGravityPipe": st.session_state['system'][edit_idx] = HybridGravityPipe(new_name, new_L, new_D, new_inv_up, new_inv_down, new_n, new_roughness, new_k_minor)
                        elif el_type == "RectangularChannel": st.session_state['system'][edit_idx] = RectangularChannel(new_name, new_L, new_W, new_inv_up, new_inv_down, new_n)
                        elif el_type == "RectangularWeir": st.session_state['system'][edit_idx] = RectangularWeir(new_name, new_L, new_crest, new_floor)
                        elif el_type == "PowerLawFlume": st.session_state['system'][edit_idx] = PowerLawFlume(new_name, new_L, new_C, new_n_exp, new_inv_up, new_inv_down)
                        elif el_type == "FixedHeadlossNode": st.session_state['system'][edit_idx] = FixedHeadlossNode(new_name, new_L, new_hl_1, new_hl_2, new_hl_3, new_hl_4, new_inv_up, new_inv_down)
                        elif el_type == "PumpStation": st.session_state['system'][edit_idx] = PumpStation(new_name, new_h0, new_q_d, new_h_d, new_inv_ww, new_inv_dis)
                        elif el_type == "FlowModifier": st.session_state['system'][edit_idx] = FlowModifier(new_name, new_pct, new_inv_up, new_inv_down)
                        save_database(st.session_state['db'])
                        st.rerun()
                elif del_clicked:
                    st.session_state['system'].pop(edit_idx)
                    save_database(st.session_state['db']) 
                    st.rerun()

    st.markdown("---")
    if st.button("🗑️ Clear Current Project"):
        st.session_state['system'].clear()
        save_database(st.session_state['db']) 
        st.rerun()

# 3. Dynamic Calculation Engine
with col2:
    st.subheader("Hydraulic Results")
    
    if len(st.session_state['system']) == 0:
        st.info(f"The project '{st.session_state['current_project']}' is currently empty. Add elements on the left.")
    else:
        system_names = [el.name for el in reversed(st.session_state['system'])]
        st.markdown("**Flow Path:** Headworks ➡️ " + " ➡️ ".join(system_names) + " ➡️ Outfall")
        
        current_multiplier = 1.0
        for element in reversed(st.session_state['system']):
            element.local_flow = flow_cfs * current_multiplier
            if type(element).__name__ == "FlowModifier":
                current_multiplier *= (element.pct / 100.0)

        tailwater = None
        dashboard_list = []
        master_export_list = []
        
        for element in st.session_state['system']:
            hgl_up, hgl_down, status = element.calculate_hydraulics(element.local_flow, tailwater)
            tailwater = hgl_up 
            local_mgd = element.local_flow / 1.5472
            
            dashboard_list.append({
                "Element Name": element.name,
                "Type": type(element).__name__,
                "Local PIF Flow (MGD)": np.round(local_mgd[3], 2),
                "ADWF U/S HGL": np.round(hgl_up[0], 2),
                "PIF U/S HGL": np.round(hgl_up[3], 2),
                "Status (PIF)": status[3]
            })

            el_type_name = type(element).__name__
            if el_type_name == "RectangularWeir":
                export_length = "N/A"
                export_dim = element.L
            elif el_type_name == "HybridGravityPipe":
                export_length = element.L
                export_dim = element.D
            elif el_type_name == "RectangularChannel":
                export_length = element.L
                export_dim = element.b
            else:
                export_length = get_attr(element, ['L'], "N/A")
                export_dim = "N/A"

            master_export_list.append({
                "Project": st.session_state['current_project'],
                "Element Name": element.name,
                "Type": el_type_name,
                "Length (ft)": export_length,
                "Width / Dia / Crest Length (ft)": export_dim,
                "Upstream Invert (ft)": get_attr(element, ['inv_up', 'inv_wet_well'], "N/A"),
                "Downstream Invert (ft)": get_attr(element, ['inv_down', 'inv_discharge'], "N/A"),
                "Weir Crest Elev (ft)": get_attr(element, ['crest_elev'], "N/A"),
                "Weir Floor Elev (ft)": get_attr(element, ['floor_elev'], "N/A"),
                "Manning's n": get_attr(element, ['n'], "N/A"),
                "Local ADWF (MGD)": np.round(local_mgd[0], 2),
                "Local AWWF (MGD)": np.round(local_mgd[1], 2),
                "Local PHWWF (MGD)": np.round(local_mgd[2], 2),
                "Local PIF (MGD)": np.round(local_mgd[3], 2),
                "ADWF U/S HGL (ft)": np.round(hgl_up[0], 3),
                "AWWF U/S HGL (ft)": np.round(hgl_up[1], 3),
                "PHWWF U/S HGL (ft)": np.round(hgl_up[2], 3),
                "PIF U/S HGL (ft)": np.round(hgl_up[3], 3),
                "PIF Status": status[3]
            })
            
        st.dataframe(pd.DataFrame(dashboard_list)[::-1], use_container_width=True)
        
        df_master = pd.DataFrame(master_export_list)[::-1]
        csv_data = df_master.to_csv(index=False).encode('utf-8')
        
        safe_name = st.session_state['current_project'].replace(" ", "_")
        st.download_button(f"📥 Download '{st.session_state['current_project']}' Export to Excel", data=csv_data, file_name=f"{safe_name}_Export.csv", mime="text/csv")

# 4. Dynamic Profile Plotting
if len(st.session_state['system']) > 0:
    st.markdown("---")
    st.subheader(f"Profile Plot: {st.session_state['current_project']}")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    scenarios = ["ADWF", "AWWF", "PHWWF", "PIF"]
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728'] 
    
    ordered_system = list(reversed(st.session_state['system']))
    
    tailwater = None
    all_hgl_up, all_hgl_down = {}, {}
    for element in st.session_state['system']:
        u, d, _ = element.calculate_hydraulics(element.local_flow, tailwater)
        all_hgl_up[id(element)] = u
        all_hgl_down[id(element)] = d
        tailwater = u

    current_x = 0

    for idx, element in enumerate(ordered_system):
        el_type = type(element).__name__
        end_x = current_x
        u_hgl = all_hgl_up[id(element)]
        d_hgl = all_hgl_down[id(element)]
        
        label_x = current_x
        label_y = 0
        
        if el_type == "RectangularWeir":
            ax.plot([current_x, current_x], [element.floor_elev, element.crest_elev], color='black', linewidth=4)
            ax.plot([current_x-10, current_x], [element.floor_elev, element.floor_elev], color='black', linewidth=4)
            for i in range(4): ax.plot([current_x-10, current_x], [u_hgl[i], u_hgl[i]], color=colors[i], linewidth=2)
            end_x = current_x 
            label_x = current_x - 5
            label_y = element.floor_elev
            
        elif el_type in ["HybridGravityPipe", "RectangularChannel", "PowerLawFlume", "FixedHeadlossNode"]:
            end_x = current_x + getattr(element, 'L', 10)
            inv_up = getattr(element, 'inv_up', 0)
            inv_down = getattr(element, 'inv_down', 0)
            ax.plot([current_x, end_x], [inv_up, inv_down], color='black', linewidth=4)
            if el_type == "HybridGravityPipe":
                ax.plot([current_x, end_x], [inv_up + element.D, inv_down + element.D], color='gray', linestyle='--')
            for i in range(4): ax.plot([current_x, end_x], [u_hgl[i], d_hgl[i]], color=colors[i], linewidth=2)
            label_x = (current_x + end_x) / 2.0
            label_y = min(inv_up, inv_down)
                
        elif el_type in ["PumpStation", "FlowModifier"]:
            inv_floor = getattr(element, 'inv_wet_well', getattr(element, 'inv_up', 0))
            inv_ceiling = getattr(element, 'inv_discharge', getattr(element, 'inv_down', 0))
            ax.plot([current_x, current_x], [inv_floor, inv_ceiling], color='black', linewidth=4, marker='o')
            end_x = current_x
            label_x = current_x
            label_y = min(inv_floor, inv_ceiling)
            
        ax.text(label_x, label_y - 1.5, element.name, ha='center', va='top', rotation=35, fontsize=9, fontweight='bold', color='dimgray')
                
        if idx < len(ordered_system) - 1:
            next_element = ordered_system[idx + 1]
            next_u_hgl = all_hgl_up[id(next_element)]
            drop_start = u_hgl if el_type == "RectangularWeir" else d_hgl
            for i in range(4):
                ax.plot([end_x, end_x], [drop_start[i], next_u_hgl[i]], color=colors[i], linewidth=2, linestyle=':')
        current_x = end_x

    ax.set_title(st.session_state['current_project'] + " Profile")
    ax.set_xlabel("Cumulative Distance (ft)")
    ax.set_ylabel("Elevation (ft)")
    ax.grid(True, linestyle=':', alpha=0.7)
    
    from matplotlib.lines import Line2D
    custom_lines = [Line2D([0], [0], color=c, lw=2) for c in colors]
    ax.legend(custom_lines, scenarios, loc='upper right', bbox_to_anchor=(1.15, 1))
    
    st.pyplot(fig)
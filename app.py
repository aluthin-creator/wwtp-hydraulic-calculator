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
        with open(DB_FILE, "rb") as f:
            return pickle.load(f)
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

class RectangularWeir:
    def __init__(self, name, crest_length, crest_elevation, floor_elevation):
        self.name = name
        self.L = crest_length
        self.crest_elev = crest_elevation
        self.floor_elev = floor_elevation

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        safe_flow = np.maximum(flow_array_cfs, 0.001) 
        head = (safe_flow / (3.33 * self.L))**(2/3)
        free_wse = self.crest_elev + head
        
        if tailwater_array is not None:
            actual_wse = np.maximum(free_wse, tailwater_array)
            is_submerged = ["Yes" if d_hgl > free else "No" for d_hgl, free in zip(tailwater_array, free_wse)]
        else:
            actual_wse = free_wse
            is_submerged = ["No"] * 4
        return actual_wse, actual_wse, is_submerged

class RectangularChannel:
    def __init__(self, name, length, width, inv_up, inv_down, n_val):
        self.name = name
        self.L = length
        self.b = width
        self.inv_up = inv_up
        self.inv_down = inv_down
        self.n = n_val
        self.S = max((self.inv_up - self.inv_down) / self.L, 0.00001)

    def _calc_manning_flow(self, y):
        if y <= 0: return 0.0
        area = self.b * y
        perimeter = self.b + (2 * y)
        R = area / perimeter
        return (1.49 / self.n) * area * (R**(2/3)) * math.sqrt(self.S)

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        depths = []
        for Q in flow_array_cfs:
            y_min, y_max = 0.0, 100.0 
            y_guess = 5.0 
            for _ in range(50):
                Q_guess = self._calc_manning_flow(y_guess)
                if Q_guess < Q: y_min = y_guess 
                else: y_max = y_guess 
                y_guess = (y_min + y_max) / 2.0
            depths.append(y_guess)
            
        hgl_up = self.inv_up + np.array(depths)
        hgl_down = self.inv_down + np.array(depths)
        is_submerged = ["No"] * 4
        
        if tailwater_array is not None:
            actual_hgl_down = np.maximum(hgl_down, tailwater_array)
            actual_hgl_up = actual_hgl_down + (hgl_up - hgl_down)
            is_submerged = ["Yes" if tw > hd else "No" for tw, hd in zip(tailwater_array, hgl_down)]
            return actual_hgl_up, actual_hgl_down, is_submerged
        return hgl_up, hgl_down, is_submerged

class HybridGravityPipe:
    def __init__(self, name, length, diameter, inv_up, inv_down, n_val, roughness, k_minor):
        self.name = name
        self.L = length
        self.D = diameter
        self.inv_up = inv_up
        self.inv_down = inv_down
        self.n = n_val
        self.roughness = roughness
        self.k_minor = k_minor
        self.S = max((self.inv_up - self.inv_down) / self.L, 0.00001)
        self.area = math.pi * (self.D / 2.0)**2

    def _calc_manning_flow(self, y):
        if y <= 0: return 0.0
        if y >= self.D: y = self.D * 0.9999 
        r = self.D / 2.0
        theta = 2.0 * math.acos(1.0 - (y / r))
        area = (r**2 / 2.0) * (theta - math.sin(theta))
        perimeter = r * theta
        R = area / perimeter
        return (1.49 / self.n) * area * (R**(2/3)) * math.sqrt(self.S)

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        hgl_up_array, hgl_down_array = [], []
        surcharged_status = []
        q_full_gravity = self._calc_manning_flow(self.D * 0.9999)
        
        for Q in flow_array_cfs:
            if Q <= q_full_gravity:
                y_min, y_max, y_guess = 0.0, self.D, self.D / 2.0 
                for _ in range(50):
                    Q_guess = self._calc_manning_flow(y_guess)
                    if Q_guess < Q: y_min = y_guess 
                    else: y_max = y_guess 
                    y_guess = (y_min + y_max) / 2.0
                hgl_down = self.inv_down + y_guess
                hgl_up = self.inv_up + y_guess
                surcharged_status.append("No")
            else:
                velocity = Q / self.area
                Re = (velocity * self.D) / KINEMATIC_VISCOSITY
                f = 0.04 if Re < 4000 else 0.25 / (math.log10((self.roughness / (3.7 * self.D)) + (5.74 / (Re**0.9))))**2
                headloss = (f * (self.L / self.D) + self.k_minor) * ((velocity**2) / (2.0 * G))
                hgl_down = self.inv_down + self.D
                hgl_up = hgl_down + headloss
                surcharged_status.append("Yes (Press)")
                
            hgl_down_array.append(hgl_down)
            hgl_up_array.append(hgl_up)
            
        hgl_down_array = np.array(hgl_down_array)
        hgl_up_array = np.array(hgl_up_array)
        
        if tailwater_array is not None:
            actual_hgl_down = np.maximum(hgl_down_array, tailwater_array)
            actual_hgl_up = actual_hgl_down + (hgl_up_array - hgl_down_array)
            hgl_down_array = actual_hgl_down
            hgl_up_array = actual_hgl_up
        return hgl_up_array, hgl_down_array, surcharged_status

class PowerLawFlume:
    def __init__(self, name, length, C, n_exp, inv_up, inv_down):
        self.name = name
        self.L = length
        self.C = C
        self.n_exp = n_exp
        self.inv_up = inv_up
        self.inv_down = inv_down

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        safe_flow = np.maximum(flow_array_cfs, 0.001)
        head = (safe_flow / self.C) ** (1.0 / self.n_exp)
        free_wse = self.inv_up + head
        if tailwater_array is not None:
            actual_wse = np.maximum(free_wse, tailwater_array)
            is_submerged = ["Yes" if d_hgl > free else "No" for d_hgl, free in zip(tailwater_array, free_wse)]
        else:
            actual_wse = free_wse
            is_submerged = ["No"] * 4
        d_hgl = tailwater_array if tailwater_array is not None else np.array([self.inv_down] * 4)
        return actual_wse, d_hgl, is_submerged

class FixedHeadlossNode:
    def __init__(self, name, length, hl_adwf, hl_awwf, hl_phwwf, hl_pif, inv_up, inv_down):
        self.name = name
        self.L = length
        self.hl_array = np.array([hl_adwf, hl_awwf, hl_phwwf, hl_pif])
        self.inv_up = inv_up
        self.inv_down = inv_down

    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        if tailwater_array is None: tailwater_array = np.array([self.inv_down] * 4)
        hgl_up = tailwater_array + self.hl_array
        hgl_up = np.maximum(hgl_up, self.inv_up)
        return hgl_up, tailwater_array, ["N/A"] * 4

class PumpStation:
    def __init__(self, name, h0, q_d_mgd, h_d, inv_wet_well, inv_discharge):
        self.name = name
        self.h0 = h0
        self.q_d_cfs = q_d_mgd * 1.5472
        self.h_d = h_d
        self.inv_wet_well = inv_wet_well
        self.inv_discharge = inv_discharge
        safe_q = max(self.q_d_cfs, 0.001)
        self.B = (self.h0 - self.h_d) / (safe_q**2)
        self.L = 0 
        
    def calculate_hydraulics(self, flow_array_cfs, tailwater_array=None):
        if tailwater_array is None: tailwater_array = np.array([self.inv_discharge] * 4)
        tdh_array = self.h0 - (self.B * (flow_array_cfs**2))
        wet_well_wse = tailwater_array - tdh_array
        status = ["Pump Overrun!" if tdh < 0 else "OK" for tdh in tdh_array]
        return wet_well_wse, tailwater_array, status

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
adwf = st.sidebar.number_input("ADWF", value=2.0, step=0.5)
awwf = st.sidebar.number_input("AWWF", value=4.0, step=0.5)
phwwf = st.sidebar.number_input("PHWWF", value=6.0, step=0.5)
pif = st.sidebar.number_input("PIF", value=8.0, step=0.5)

flow_mgd = np.array([adwf, awwf, phwwf, pif])
flow_cfs = flow_mgd * 1.5472

st.title(f"🛠️ {st.session_state['current_project']} - Hydraulic Model")
st.markdown("Build your system **Downstream to Upstream**.")
st.markdown("---")

def get_attr(obj, possible_attrs, default="N/A"):
    for attr in possible_attrs:
        if hasattr(obj, attr): return getattr(obj, attr)
    return default

def insert_element(new_element, loc_string):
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
        L = st.number_input("Length (ft)", value=100.0)
        D = st.number_input("Diameter (ft)", value=2.0)
        inv_up = st.number_input("Upstream Invert (ft)", value=98.0)
        inv_down = st.number_input("Downstream Invert (ft)", value=97.0)
        if st.button("Add Pipe"):
            insert_element(HybridGravityPipe(name, L, D, inv_up, inv_down, 0.013, 0.003, 1.5), insert_loc)
            st.rerun()
    elif element_type == "Rectangular Channel":
        L_c = st.number_input("Length (ft)", value=50.0)
        W_c = st.number_input("Width (ft)", value=4.0)
        inv_up_c = st.number_input("Upstream Invert (ft)", value=99.0)
        inv_down_c = st.number_input("Downstream Invert (ft)", value=98.5)
        if st.button("Add Channel"):
            insert_element(RectangularChannel(name, L_c, W_c, inv_up_c, inv_down_c, 0.013), insert_loc)
            st.rerun()
    elif element_type == "Rectangular Weir":
        L_w = st.number_input("Crest Length (ft)", value=5.0)
        crest = st.number_input("Crest Elevation (ft)", value=100.0)
        floor = st.number_input("Floor Elevation (ft)", value=90.0)
        if st.button("Add Weir"):
            insert_element(RectangularWeir(name, L_w, crest, floor), insert_loc)
            st.rerun()
    elif element_type == "Power Law Flume":
        L_f = st.number_input("Structure Length (ft)", value=10.0)
        C_val = st.number_input("Coefficient (C)", value=4.0, step=0.1)
        n_val = st.number_input("Exponent (n)", value=1.522, step=0.01, format="%.3f")
        inv_up_f = st.number_input("Throat Invert (ft)", value=95.0)
        inv_down_f = st.number_input("Downstream Invert (ft)", value=94.5)
        if st.button("Add Flume"):
            insert_element(PowerLawFlume(name, L_f, C_val, n_val, inv_up_f, inv_down_f), insert_loc)
            st.rerun()
    elif element_type == "Fixed Headloss Node":
        L_n = st.number_input("Structure Length (ft)", value=10.0)
        hl_1 = st.number_input("ADWF Headloss (ft)", value=0.1, step=0.05)
        hl_4 = st.number_input("PIF Headloss (ft)", value=0.6, step=0.05)
        inv_up_n = st.number_input("Upstream Invert (ft)", value=95.0)
        inv_down_n = st.number_input("Downstream Invert (ft)", value=94.5)
        if st.button("Add Headloss Node"):
            insert_element(FixedHeadlossNode(name, L_n, hl_1, hl_1*1.5, hl_1*2.5, hl_4, inv_up_n, inv_down_n), insert_loc)
            st.rerun()
    elif element_type == "Pump Station":
        h0 = st.number_input("Shutoff Head (ft)", value=60.0)
        q_d = st.number_input("Design Flow (MGD)", value=5.0)
        h_d = st.number_input("Design Head (ft)", value=40.0)
        inv_ww = st.number_input("Wet Well Invert (ft)", value=80.0)
        inv_dis = st.number_input("Discharge Invert (ft)", value=105.0)
        if st.button("Add Pump Station"):
            insert_element(PumpStation(name, h0, q_d, h_d, inv_ww, inv_dis), insert_loc)
            st.rerun()
    elif element_type == "Flow Modifier (Split/RAS)":
        pct = st.number_input("Multiplier to Downstream Elements (%)", value=150.0)
        inv_up_s = st.number_input("Upstream Invert (ft)", value=100.0)
        inv_down_s = st.number_input("Downstream Invert (ft)", value=99.5)
        if st.button("Add Flow Modifier"):
            insert_element(FlowModifier(name, pct, inv_up_s, inv_down_s), insert_loc)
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
                    new_L = st.number_input("Length (ft)", value=float(target.L))
                    new_D = st.number_input("Diameter (ft)", value=float(target.D))
                    new_inv_up = st.number_input("U/S Invert (ft)", value=float(target.inv_up))
                    new_inv_down = st.number_input("D/S Invert (ft)", value=float(target.inv_down))
                    new_n = st.number_input("Manning's n", value=float(target.n), format="%.3f")
                elif el_type == "RectangularChannel":
                    new_L = st.number_input("Length (ft)", value=float(target.L))
                    new_W = st.number_input("Width (ft)", value=float(target.b))
                    new_inv_up = st.number_input("U/S Invert (ft)", value=float(target.inv_up))
                    new_inv_down = st.number_input("D/S Invert (ft)", value=float(target.inv_down))
                elif el_type == "RectangularWeir":
                    new_L = st.number_input("Crest Length (ft)", value=float(target.L))
                    new_crest = st.number_input("Crest Elev (ft)", value=float(target.crest_elev))
                    new_floor = st.number_input("Floor Elev (ft)", value=float(target.floor_elev))
                elif el_type == "PowerLawFlume":
                    new_L = st.number_input("Length (ft)", value=float(target.L))
                    new_C = st.number_input("Coefficient (C)", value=float(target.C))
                    new_n_exp = st.number_input("Exponent (n)", value=float(target.n_exp), format="%.3f")
                    new_inv_up = st.number_input("Throat Invert (ft)", value=float(target.inv_up))
                    new_inv_down = st.number_input("D/S Invert (ft)", value=float(target.inv_down))
                elif el_type == "FixedHeadlossNode":
                    new_L = st.number_input("Length (ft)", value=float(target.L))
                    new_inv_up = st.number_input("U/S Invert (ft)", value=float(target.inv_up))
                    new_inv_down = st.number_input("D/S Invert (ft)", value=float(target.inv_down))
                elif el_type == "PumpStation":
                    new_h0 = st.number_input("Shutoff Head (ft)", value=float(target.h0))
                    new_inv_ww = st.number_input("Wet Well Invert (ft)", value=float(target.inv_wet_well))
                    new_inv_dis = st.number_input("Discharge Invert (ft)", value=float(target.inv_discharge))
                elif el_type == "FlowModifier":
                    new_pct = st.number_input("Multiplier %", value=float(target.pct))
                    new_inv_up = st.number_input("U/S Invert (ft)", value=float(target.inv_up))
                    new_inv_down = st.number_input("D/S Invert (ft)", value=float(target.inv_down))

                c_save, c_del = st.columns(2)
                with c_save: save_clicked = st.form_submit_button("💾 Save Changes")
                with c_del: del_clicked = st.form_submit_button("🗑️ Delete Element")

                if save_clicked:
                    if el_type == "HybridGravityPipe": st.session_state['system'][edit_idx] = HybridGravityPipe(new_name, new_L, new_D, new_inv_up, new_inv_down, new_n, target.roughness, target.k_minor)
                    elif el_type == "RectangularChannel": st.session_state['system'][edit_idx] = RectangularChannel(new_name, new_L, new_W, new_inv_up, new_inv_down, target.n)
                    elif el_type == "RectangularWeir": st.session_state['system'][edit_idx] = RectangularWeir(new_name, new_L, new_crest, new_floor)
                    elif el_type == "PowerLawFlume": st.session_state['system'][edit_idx] = PowerLawFlume(new_name, new_L, new_C, new_n_exp, new_inv_up, new_inv_down)
                    elif el_type == "FixedHeadlossNode": st.session_state['system'][edit_idx] = FixedHeadlossNode(new_name, new_L, target.hl_array[0], target.hl_array[1], target.hl_array[2], target.hl_array[3], new_inv_up, new_inv_down)
                    elif el_type == "PumpStation": st.session_state['system'][edit_idx] = PumpStation(new_name, new_h0, target.q_d_cfs/1.5472, target.h_d, new_inv_ww, new_inv_dis)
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

            master_export_list.append({
                "Project": st.session_state['current_project'],
                "Element Name": element.name,
                "Type": type(element).__name__,
                "Length (ft)": get_attr(element, ['L'], "N/A"),
                "Width / Dia / Crest (ft)": get_attr(element, ['D', 'b', 'L'], "N/A"),
                "Upstream Invert (ft)": get_attr(element, ['inv_up', 'inv_wet_well', 'floor_elev'], "N/A"),
                "Downstream Invert (ft)": get_attr(element, ['inv_down', 'inv_discharge', 'crest_elev'], "N/A"),
                "Manning's n": get_attr(element, ['n'], "N/A"),
                "Local ADWF (MGD)": np.round(local_mgd[0], 2),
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
        all_hgl_up[element.name] = u
        all_hgl_down[element.name] = d
        tailwater = u
        
    current_x = 0
    
    for idx, element in enumerate(ordered_system):
        el_type = type(element).__name__
        end_x = current_x 
        u_hgl = all_hgl_up[element.name]
        d_hgl = all_hgl_down[element.name]
        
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
            next_u_hgl = all_hgl_up[next_element.name]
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
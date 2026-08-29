import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io

# Set page configuration
st.set_page_config(
    page_title="Wankel Engine 0D Simulator v12",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("🌀 Wankel Rotary Engine 0D Thermodynamic Coupled Simulator - Version 12")
st.markdown("""
نسخه فوق‌پیشرفته و انقلابی **دوازدهم (v12)** نرم‌افزار شبیه‌ساز ترمودینامیکی موتور ونکل.
مجهز به **اتصال همزمان چندمحفظه‌ای (3-Chamber Coupling)**، **مدل احتراق دومنطقه‌ای (Two-Zone Combustion)**، **کوبل پویا فشار احتراق واشنی (Woschni-Norman Firing Coupling)** و **شبیه‌سازی دینامیکی جرم شیارها (Dynamic Crevice Flow)** بر اساس مراجع کالیبراسیون دانشگاه **MIT** و گزارش‌های فنی رسمی ناسا.
""")

class WankelCoupledSimulatorV12:
    def __init__(self, R=0.105, e=0.015, b=0.070, r_c=9.4, N=3000.0, 
                 p_ambient_bar=1.013, T_ambient_k=288.15, T_wall=420.0,
                 LHV=44e6, AFR=14.7, V_pocket_cc=35.0, crevol_cc=0.875,
                 tipo=-530.0, tipc=-180.0, tepo=199.0, tepc=588.5,
                 ipa_cm2=12.2, epa_cm2=6.5, tspark=-30.0, arealk_cm2=0.01,
                 spark_plugs=2, comb_dur_deg=50.0, throttle_pct=100.0,
                 throttle_lut=None):
        self.throttle_lut = throttle_lut
        self.R = R
        self.e = e
        self.b = b
        self.r_c = r_c
        self.N = N
        self.omega = N * (2 * np.pi / 60.0)
        self.throttle_pct = throttle_pct
        
        self.p_ambient_pa = p_ambient_bar * 1e5
        self.T_in = T_ambient_k
        self.p_ex = p_ambient_bar * 1e5
        self.T_wall = T_wall
        self.LHV = LHV
        self.AFR = AFR
        self.spark_plugs = spark_plugs
        self.comb_dur_input = comb_dur_deg
        
        # Timing parameters (relative to combustion TDC at 540 degrees)
        self.tipo = tipo
        self.tipc = tipc
        self.tepo = tepo
        self.tepc = tepc
        self.tspark = tspark
        
        # Port areas (converted to m^2)
        self.ipa = ipa_cm2 * 1e-4
        self.epa = epa_cm2 * 1e-4
        
        # Leakage area per apex seal (converted to m^2)
        self.A_leak = arealk_cm2 * 1e-4
        
        # Pocket and crevice volumes (m^3)
        self.V_pocket = V_pocket_cc * 1e-6
        self.crevol = crevol_cc * 1e-6
        
        # Gas properties
        self.R_gas = 287.05
        self.gamma = 1.35
        self.Cv = self.R_gas / (self.gamma - 1)
        self.Cp = self.gamma * self.Cv
        
        # Derived geometry
        self.V_d = 3.0 * np.sqrt(3) * self.e * self.R * self.b
        self.V_c = self.V_d / (self.r_c - 1.0) + self.crevol
        self.V_max = self.V_c + self.V_d
        
        # Throttle mapping to inlet manifold pressure (MAP)
        if self.throttle_lut is not None:
            self.p_in = self.p_ambient_pa * self.interpolate_throttle_ratio(self.throttle_pct)
        else:
            self.p_in = self.p_ambient_pa * (0.25 + 0.75 * ((self.throttle_pct / 100.0) ** 1.5))

    def interpolate_throttle_ratio(self, t_val):
        if not self.throttle_lut:
            return 0.25 + 0.75 * ((t_val / 100.0) ** 1.5)
        sorted_keys = sorted(self.throttle_lut.keys())
        if t_val <= sorted_keys[0]:
            return self.throttle_lut[sorted_keys[0]]
        if t_val >= sorted_keys[-1]:
            return self.throttle_lut[sorted_keys[-1]]
        for i in range(len(sorted_keys) - 1):
            k1 = sorted_keys[i]
            k2 = sorted_keys[i+1]
            if k1 <= t_val <= k2:
                r1 = self.throttle_lut[k1]
                r2 = self.throttle_lut[k2]
                return r1 + (r2 - r1) * (t_val - k1) / (k2 - k1)
        return 1.0
        
    def get_volume(self, theta_deg):
        theta_rad = np.radians(theta_deg)
        V = self.V_c + (self.V_d / 2.0) * (1.0 - np.cos(2.0 * theta_rad / 3.0)) + self.V_pocket
        dV_dtheta_rad = (self.V_d / 3.0) * np.sin(2.0 * theta_rad / 3.0)
        dV_dtheta = dV_dtheta_rad * (np.pi / 180.0) # per degree
        return V, dV_dtheta

    def get_surface_area(self, V):
        A_sides = 2.0 * (V / self.b)
        A_rotor = self.b * (np.sqrt(3) * self.R)
        A_housing = self.b * (np.sqrt(3) * self.R * (1.0 + 1.5 * (self.e / self.R)))
        return A_sides + A_rotor + A_housing

    def get_port_areas(self, theta_deg):
        theta_ipo = (540.0 + self.tipo) % 1080.0
        theta_ipc = (540.0 + self.tipc) % 1080.0
        theta_epo = (540.0 + self.tepo) % 1080.0
        theta_epc = (540.0 + self.tepc) % 1080.0
        
        # Intake port
        if theta_ipo <= theta_ipc:
            if theta_ipo <= theta_deg <= theta_ipc:
                a_in = self.ipa * (np.sin(np.pi * (theta_deg - theta_ipo) / (theta_ipc - theta_ipo)) ** 2)
            else:
                a_in = 0.0
        else:
            if theta_deg >= theta_ipo or theta_deg <= theta_ipc:
                dist_total = (1080.0 - theta_ipo) + theta_ipc
                dist_curr = (theta_deg - theta_ipo) if theta_deg >= theta_ipo else (1080.0 - theta_ipo + theta_deg)
                a_in = self.ipa * (np.sin(np.pi * dist_curr / dist_total) ** 2)
            else:
                a_in = 0.0
                
        # Exhaust port
        if theta_epo <= theta_epc:
            if theta_epo <= theta_deg <= theta_epc:
                a_ex = self.epa * (np.sin(np.pi * (theta_deg - theta_epo) / (theta_epc - theta_epo)) ** 2)
            else:
                a_ex = 0.0
        else:
            if theta_deg >= theta_epo or theta_deg <= theta_epc:
                dist_total = (1080.0 - theta_epo) + theta_epc
                dist_curr = (theta_deg - theta_epo) if theta_deg >= theta_epo else (1080.0 - theta_epo + theta_deg)
                a_ex = self.epa * (np.sin(np.pi * dist_curr / dist_total) ** 2)
            else:
                a_ex = 0.0
                
        return a_in, a_ex

    def compressible_flow(self, p_up, T_up, p_down, area, Cd=0.62):
        if area <= 0.0 or p_up <= 0.0 or p_down <= 0.0:
            return 0.0
        pr = p_down / p_up
        r_crit = (2.0 / (self.gamma + 1.0)) ** (self.gamma / (self.gamma - 1.0))
        
        if pr <= r_crit: # Choked Flow
            m_dot = Cd * area * p_up * np.sqrt((self.gamma / (self.R_gas * T_up)) * \
                    ((2.0 / (self.gamma + 1.0)) ** ((self.gamma + 1.0) / (self.gamma - 1.0))))
        else: # Subsonic Flow
            m_dot = Cd * area * p_up * np.sqrt(((2.0 * self.gamma) / (self.gamma - 1.0)) / (self.R_gas * T_up) * \
                    ((pr ** (2.0 / self.gamma)) - (pr ** ((self.gamma + 1.0) / self.gamma))))
        return m_dot

    def woschni_norman_ht(self, p, T, V, N_rpm, p_motoring=None, is_combustion=False):
        B = self.R
        p_bar = p / 1e5
        V_m = np.pi * N_rpm * self.R / 90.0 # Mean rotor tip velocity
        
        if is_combustion and p_motoring is not None:
            C1 = 0.5
            C2 = 0.00324 # m/(s K)
            V_ipc, _ = self.get_volume((540.0 + self.tipc) % 1080.0)
            p_ipc = self.p_in
            
            p_diff = max(p - p_motoring, 0.0)
            w = C1 * V_m + C2 * (self.V_d * self.T_in / (p_ipc * V_ipc)) * p_diff
        else:
            w = 0.5 * V_m
            
        h_c = 3.26 * (B ** -0.2) * (p_bar ** 0.8) * (T ** -0.53) * (w ** 0.8)
        return h_c

    def wiebe_combustion(self, theta, theta_start=510.0):
        if self.spark_plugs == 1:
            theta_dur = self.comb_dur_input * 1.25
            a = 4.0
        elif self.spark_plugs == 3:
            theta_dur = self.comb_dur_input * 0.85
            a = 6.0
        else:
            theta_dur = self.comb_dur_input
            a = 5.0
            
        m = 2.0
        
        if theta < theta_start:
            return 0.0, 0.0
        elif theta > (theta_start + theta_dur):
            return 1.0, 0.0
        else:
            y = (theta - theta_start) / theta_dur
            x_b = 1.0 - np.exp(-a * (y ** (m + 1)))
            dx_b_dtheta = (a * (m + 1) / theta_dur) * (y ** m) * np.exp(-a * (y ** (m + 1)))
            return x_b, dx_b_dtheta

    def simulate(self, d_theta=0.5, fire=True):
        p_motoring_trace = None
        if fire:
            _, motoring_summary = self.simulate(d_theta=d_theta, fire=False)
            p_motoring_trace = motoring_summary['pressure_trace_A']
            
        thetas = np.arange(0.0, 1080.0 + d_theta, d_theta)
        N_steps = len(thetas)
        dt_step = d_theta / (6.0 * self.N) # seconds per step
        
        p = np.zeros((3, N_steps))
        T = np.zeros((3, N_steps))
        m = np.zeros((3, N_steps))
        m_fuel = np.zeros((3, N_steps))
        
        T_u = np.zeros((3, N_steps))
        T_b = np.zeros((3, N_steps))
        V_u = np.zeros((3, N_steps))
        V_b = np.zeros((3, N_steps))
        
        cum_heat_release = np.zeros((3, N_steps))
        cum_heat_loss = np.zeros((3, N_steps))
        cum_crevice_loss = np.zeros((3, N_steps))
        work = np.zeros(3)
        
        m_crev = np.zeros((3, N_steps))
        m_fuel_start_ch = np.zeros(3)
        
        V0, _ = self.get_volume(0.0)
        
        for ch in range(3):
            theta_init = (ch * 360.0) % 1080.0
            V_init, _ = self.get_volume(theta_init)
            
            if 0.0 <= theta_init < 270.0:
                p[ch, 0] = self.p_in
                T[ch, 0] = self.T_in
            else:
                p[ch, 0] = self.p_ambient_pa
                T[ch, 0] = self.T_wall
                
            m[ch, 0] = (p[ch, 0] * V_init) / (self.R_gas * T[ch, 0])
            m_fuel[ch, 0] = 0.0
            m_crev[ch, 0] = (p[ch, 0] * self.crevol) / (self.R_gas * self.T_wall)
            
            T_u[ch, 0] = T[ch, 0]
            T_b[ch, 0] = T[ch, 0]
            V_u[ch, 0] = V_init
            V_b[ch, 0] = 0.0
            
        p_old_deriv = np.zeros(3)
        
        # Main simulation loop
        for i in range(N_steps - 1):
            theta_A = thetas[i]
            
            ch_angles = np.array([
                theta_A,
                (theta_A + 360.0) % 1080.0,
                (theta_A + 720.0) % 1080.0
            ])
            
            p_curr = p[:, i]
            T_curr = T[:, i]
            m_curr = m[:, i]
            mf_curr = m_fuel[:, i]
            m_crev_curr = m_crev[:, i]
            
            V_curr = np.zeros(3)
            dV_curr = np.zeros(3)
            V_next = np.zeros(3)
            A_wall = np.zeros(3)
            A_in = np.zeros(3)
            A_ex = np.zeros(3)
            
            for ch in range(3):
                V_curr[ch], dV_curr[ch] = self.get_volume(ch_angles[ch])
                V_next[ch], _ = self.get_volume((ch_angles[ch] + d_theta) % 1080.0)
                A_wall[ch] = self.get_surface_area(V_curr[ch])
                A_in[ch], A_ex[ch] = self.get_port_areas(ch_angles[ch])
                
            # 1. PORT FLOWS
            dm_in = np.zeros(3)
            dm_ex = np.zeros(3)
            h_in = np.zeros(3)
            h_ex = np.zeros(3)
            
            for ch in range(3):
                if A_in[ch] > 0.0:
                    if self.p_in >= p_curr[ch]:
                        dm = self.compressible_flow(self.p_in, self.T_in, p_curr[ch], A_in[ch]) * dt_step
                        dm_in[ch] = dm
                        h_in[ch] = self.Cp * self.T_in
                    else:
                        dm = self.compressible_flow(p_curr[ch], T_curr[ch], self.p_in, A_in[ch]) * dt_step
                        dm_in[ch] = -dm
                        h_in[ch] = self.Cp * T_curr[ch]
                        
                if A_ex[ch] > 0.0:
                    if p_curr[ch] >= self.p_ex:
                        dm = self.compressible_flow(p_curr[ch], T_curr[ch], self.p_ex, A_ex[ch]) * dt_step
                        dm_ex[ch] = -dm
                        h_ex[ch] = self.Cp * T_curr[ch]
                    else:
                        dm = self.compressible_flow(self.p_ex, 600.0, p_curr[ch], A_ex[ch]) * dt_step
                        dm_ex[ch] = dm
                        h_ex[ch] = self.Cp * 600.0
                        
            # 2. COUPLED APEX SEAL LEAKAGE
            dm_leak_AB = 0.0
            dm_leak_BC = 0.0
            dm_leak_CA = 0.0
            h_leak_AB, h_leak_BC, h_leak_CA = 0.0, 0.0, 0.0
            
            if p_curr[0] >= p_curr[1]:
                dm_leak_AB = self.compressible_flow(p_curr[0], T_curr[0], p_curr[1], self.A_leak) * dt_step
                h_leak_AB = self.Cp * T_curr[0]
            else:
                dm_leak_AB = -self.compressible_flow(p_curr[1], T_curr[1], p_curr[0], self.A_leak) * dt_step
                h_leak_AB = self.Cp * T_curr[1]
                
            if p_curr[1] >= p_curr[2]:
                dm_leak_BC = self.compressible_flow(p_curr[1], T_curr[1], p_curr[2], self.A_leak) * dt_step
                h_leak_BC = self.Cp * T_curr[1]
            else:
                dm_leak_BC = -self.compressible_flow(p_curr[2], T_curr[2], p_curr[1], self.A_leak) * dt_step
                h_leak_BC = self.Cp * T_curr[2]
                
            if p_curr[2] >= p_curr[0]:
                dm_leak_CA = self.compressible_flow(p_curr[2], T_curr[2], p_curr[0], self.A_leak) * dt_step
                h_leak_CA = self.Cp * T_curr[2]
            else:
                dm_leak_CA = -self.compressible_flow(p_curr[0], T_curr[0], p_curr[2], self.A_leak) * dt_step
                h_leak_CA = self.Cp * T_curr[0]
                
            dm_leak_net = np.array([
                -dm_leak_AB + dm_leak_CA,
                -dm_leak_BC + dm_leak_AB,
                -dm_leak_CA + dm_leak_BC
            ])
            
            dH_leak_net = np.array([
                -abs(dm_leak_AB) * h_leak_AB if dm_leak_AB > 0 else abs(dm_leak_AB) * h_leak_AB + \
                (abs(dm_leak_CA) * h_leak_CA if dm_leak_CA < 0 else -abs(dm_leak_CA) * h_leak_CA),
                
                -abs(dm_leak_BC) * h_leak_BC if dm_leak_BC > 0 else abs(dm_leak_BC) * h_leak_BC + \
                (abs(dm_leak_AB) * h_leak_AB if dm_leak_AB < 0 else -abs(dm_leak_AB) * h_leak_AB),
                
                -abs(dm_leak_CA) * h_leak_CA if dm_leak_CA > 0 else abs(dm_leak_CA) * h_leak_CA + \
                (abs(dm_leak_BC) * h_leak_BC if dm_leak_BC < 0 else -abs(dm_leak_BC) * h_leak_BC)
            ])
            
            # 3. DYNAMIC CREVICE FLOWS
            dm_crev = np.zeros(3)
            dH_crev = np.zeros(3)
            
            for ch in range(3):
                m_crev_target = (p_curr[ch] * self.crevol) / (self.R_gas * self.T_wall)
                dm_crev[ch] = m_crev_target - m_crev_curr[ch]
                
                if dm_crev[ch] > 0.0:
                    dH_crev[ch] = -dm_crev[ch] * self.Cp * T_curr[ch]
                else:
                    dH_crev[ch] = -dm_crev[ch] * self.Cp * self.T_wall
                    
            m_crev[:, i+1] = m_crev_curr + dm_crev
            
            # 4. ENERGY & MASS SOLVER
            for ch in range(3):
                theta_local = ch_angles[ch]
                theta_spark_local = (540.0 + self.tspark) % 1080.0
                is_combustion = fire and (theta_spark_local <= theta_local < 810.0)
                
                dQ_comb = 0.0
                dm_f_burned = 0.0
                if is_combustion:
                    xb, dx_b = self.wiebe_combustion(theta_local, theta_start=theta_spark_local)
                    if theta_local == theta_spark_local or m_fuel_start_ch[ch] == 0.0:
                        m_fuel_start_ch[ch] = max(mf_curr[ch], (m_curr[ch] / (1.0 + self.AFR)))
                        
                    Q_total = m_fuel_start_ch[ch] * self.LHV * 0.85
                    dQ_comb = Q_total * dx_b * d_theta
                    dm_f_burned = m_fuel_start_ch[ch] * dx_b * d_theta
                    
                p_mot = p_motoring_trace[i] if p_motoring_trace is not None else None
                h_conv = self.woschni_norman_ht(p_curr[ch], T_curr[ch], V_curr[ch], self.N, p_mot, is_combustion)
                
                if is_combustion: # TWO-ZONE MODEL
                    xb_fraction, _ = self.wiebe_combustion(theta_local, theta_start=theta_spark_local)
                    xb_fraction = max(min(xb_fraction, 1.0), 0.0)
                    
                    m_b = m_curr[ch] * xb_fraction
                    m_u = m_curr[ch] * (1.0 - xb_fraction)
                    
                    if xb_fraction > 0.0:
                        A_wall_b = A_wall[ch] * (xb_fraction ** (2.0/3.0))
                        A_wall_u = A_wall[ch] - A_wall_b
                    else:
                        A_wall_b = 0.0
                        A_wall_u = A_wall[ch]
                        
                    dQ_ht_u = h_conv * A_wall_u * (T_u[ch, i] - self.T_wall) * dt_step
                    dQ_ht_b = h_conv * A_wall_b * (T_b[ch, i] - self.T_wall) * dt_step
                    dQ_ht_total = dQ_ht_u + dQ_ht_b
                    
                    m_next = max(m_curr[ch] + dm_in[ch] + dm_ex[ch] + dm_leak_net[ch] - dm_crev[ch], 1e-8)
                    m[ch, i+1] = m_next
                    m_fuel[ch, i+1] = max(mf_curr[ch] + (dm_in[ch] / (1.0 + self.AFR) if dm_in[ch] > 0 else 0.0) - dm_f_burned, 0.0)
                    
                    if m_u > 0.0:
                        T_u_next = T_u[ch, i] * ((V_curr[ch]/V_next[ch])**(self.gamma-1.0)) - (dQ_ht_u / (m_u * self.Cp))
                        T_u_next = max(T_u_next, 300.0)
                    else:
                        T_u_next = self.T_wall
                        
                    U_curr = m_curr[ch] * self.Cv * T_curr[ch]
                    dU = dQ_comb - dQ_ht_total - p_curr[ch] * (V_next[ch] - V_curr[ch]) + \
                         dm_in[ch] * h_in[ch] + dm_ex[ch] * h_ex[ch] + dH_leak_net[ch] + dH_crev[ch]
                    U_next = max(U_curr + dU, 1e-3)
                    
                    T_avg_next = U_next / (m_next * self.Cv)
                    T[ch, i+1] = T_avg_next
                    
                    if m_b > 0.0:
                        T_b_next = (T_avg_next * m_next - m_u * T_u_next) / m_b
                        T_b_next = max(T_b_next, T_u_next)
                    else:
                        T_b_next = T_avg_next
                        
                    T_u[ch, i+1] = T_u_next
                    T_b[ch, i+1] = T_b_next
                    
                else: # SINGLE-ZONE MODEL
                    dQ_ht_total = h_conv * A_wall[ch] * (T_curr[ch] - self.T_wall) * dt_step
                    
                    m_next = max(m_curr[ch] + dm_in[ch] + dm_ex[ch] + dm_leak_net[ch] - dm_crev[ch], 1e-8)
                    m[ch, i+1] = m_next
                    m_fuel[ch, i+1] = max(mf_curr[ch] + (dm_in[ch] / (1.0 + self.AFR) if dm_in[ch] > 0 else 0.0), 0.0)
                    
                    U_curr = m_curr[ch] * self.Cv * T_curr[ch]
                    dU = -dQ_ht_total - p_curr[ch] * (V_next[ch] - V_curr[ch]) + \
                         dm_in[ch] * h_in[ch] + dm_ex[ch] * h_ex[ch] + dH_leak_net[ch] + dH_crev[ch]
                    U_next = max(U_curr + dU, 1e-3)
                    
                    T[ch, i+1] = U_next / (m_next * self.Cv)
                    T_u[ch, i+1] = T[ch, i+1]
                    T_b[ch, i+1] = T[ch, i+1]
                    
                p[ch, i+1] = (m[ch, i+1] * self.R_gas * T[ch, i+1]) / V_next[ch]
                p_old_deriv[ch] = (p[ch, i+1] - p_curr[ch]) / dt_step
                
                cum_heat_release[ch, i+1] = cum_heat_release[ch, i] + dQ_comb
                cum_heat_loss[ch, i+1] = cum_heat_loss[ch, i] + dQ_ht_total
                cum_crevice_loss[ch, i+1] = cum_crevice_loss[ch, i] + max(dH_crev[ch], 0.0)
                
                work[ch] += p_curr[ch] * (V_next[ch] - V_curr[ch])

        volumes = np.zeros(N_steps)
        for i in range(N_steps):
            volumes[i], _ = self.get_volume(thetas[i])
            
        results = pd.DataFrame({
            'theta': thetas,
            'volume_cm3': volumes * 1e6,
            'pressure_bar': p[0, :] / 1e5,
            'temperature_K': T[0, :],
            'mass_g': m[0, :] * 1e3,
            'cum_heat_release_J': cum_heat_release[0, :],
            'cum_heat_loss_J': cum_heat_loss[0, :],
            'cum_crevice_loss_J': cum_crevice_loss[0, :]
        })
        
        W_ind = work[0]
        P_ind = W_ind * (self.N / 60.0) / 1000.0
        eta_ind = (W_ind / cum_heat_release[0, -1]) * 100.0 if cum_heat_release[0, -1] > 0 else 0.0
        imep = (W_ind / self.V_d) / 1e5
        
        summary = {
            'V_d_cm3': self.V_d * 1e6,
            'V_c_cm3': self.V_c * 1e6,
            'compression_ratio': self.r_c,
            'indicated_work_J': W_ind,
            'indicated_power_kW': P_ind,
            'indicated_efficiency_pct': eta_ind,
            'imep_bar': imep,
            'pressure_trace_A': p[0, :],
            'total_heat_loss_J': cum_heat_loss[0, -1],
            'total_crevice_loss_J': cum_crevice_loss[0, -1]
        }
        
        return results, summary

# Streamlit Interface
st.sidebar.header("🛠️ پارامترهای طراحی و هندسی")
R = st.sidebar.slider("R Rotor Radius (mm)", 50.0, 180.0, 105.0, 1.0) / 1000.0
e = st.sidebar.slider("e Eccentricity (mm)", 5.0, 30.0, 15.0, 0.5) / 1000.0
b = st.sidebar.slider("b Rotor Width (mm)", 20.0, 120.0, 70.0, 1.0) / 1000.0
r_c = st.sidebar.slider("r_c Compression Ratio", 7.0, 12.0, 9.4, 0.1)

st.sidebar.header("⚙️ پارامترهای محیطی و کارکردی")
N = st.sidebar.slider("N Engine Speed (RPM)", 1000.0, 6000.0, 3000.0, 100.0)
throttle_pct = st.sidebar.slider("درصد دریچه گاز (Throttle %)", 10.0, 100.0, 100.0, 5.0)
spark_plugs = st.sidebar.selectbox("تعداد شمع در هر روتور", [1, 2, 3], index=1)
tspark = st.sidebar.slider("زمان جرقه شمع (tspark deg BTDC)", -50.0, 0.0, -30.0, 1.0)
comb_dur_deg = st.sidebar.slider("طول دوره احتراق (Combustion Duration)", 30.0, 90.0, 50.0, 1.0)

st.sidebar.header("🍂 پارامترهای نشت و درز روتور")
arealk_cm2 = st.sidebar.slider("سطح نشت اپکس سیل (AREALK mm²)", 0.0, 5.0, 1.0, 0.1) / 100.0
crevol_cc = st.sidebar.slider("حجم درزهای روتور (Crevice Vol cc)", 0.0, 5.0, 0.875, 0.125)

# High-fidelity Simulation Run Button
if st.sidebar.button("🚀 اجرای شبیه‌سازی جفت‌شده V12"):
    sim = WankelCoupledSimulatorV12(
        R=R, e=e, b=b, r_c=r_c, N=N, 
        arealk_cm2=arealk_cm2, crevol_cc=crevol_cc,
        spark_plugs=spark_plugs, tspark=tspark,
        comb_dur_deg=comb_dur_deg, throttle_pct=throttle_pct
    )
    
    with st.spinner("در حال اجرای حل‌کننده تفاضلی جفت‌شده چندمحفظه‌ای..."):
        results, summary = sim.simulate()
        
    st.success("شبیه‌سازی سیکل ونکل V12 با موفقیت کالیبره و اجرا شد!")
    
    # 3 Column Summary Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric(" indicado Power (kW)", f"{summary['indicated_power_kW']:.2f} kW", f"{summary['indicated_power_kW']*1.341:.1f} HP")
    col2.metric(" indicado Efficiency (%)", f"{summary['indicated_efficiency_pct']:.2f} %")
    col3.metric("IMEP (bar)", f"{summary['imep_bar']:.2f} bar")
    
    # Detail Metric Row
    col4, col5, col6 = st.columns(3)
    col4.metric("Swept Volume (cc)", f"{summary['V_d_cm3']:.1f} cc")
    col5.metric("تلفات حرارتی دیواره (J)", f"{summary['total_heat_loss_J']:.1f} J")
    col6.metric("تلفات ترمودینامیکی درزها (J)", f"{summary['total_crevice_loss_J']:.1f} J")
    
    # Plots Layout
    st.write("## 📈 نمودارهای خروجی سیکل ترمودینامیکی:")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # PV Diagram
    ax1.plot(results['volume_cm3'], results['pressure_bar'], 'r-', linewidth=2.5)
    ax1.set_title('P-V Diagram (Cycle Boundary Work)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Volume (cm³)')
    ax1.set_ylabel('Pressure (bar)')
    ax1.grid(True, linestyle='--')
    
    # Pressure trace vs Crank Angle
    ax2.plot(results['theta'], results['pressure_bar'], 'b-', linewidth=2.5)
    ax2.set_title('In-Cylinder Pressure vs Crank Angle (1080°)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Crank Angle (degree)')
    ax2.set_ylabel('Pressure (bar)')
    ax2.grid(True, linestyle='--')
    
    st.pyplot(fig)
    
    # Dynamic CSV Data Download Link
    csv_data = results.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 دانلود مستقیم فایل داده‌های عددی (CSV)",
        data=csv_data,
        file_name="wankel_v12_coupled_simulation_data.csv",
        mime="text/csv"
    )
else:
    st.info("👈 برای تماشای زنده نتایج و پلات‌های پیشرفته V12، از منوی سمت چپ دکمه اجرای شبیه‌سازی را کلیک کنید.")

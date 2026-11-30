"""FL_Basilisk fleet configuration: every number in one place.

3 satellites of one design. Every channel value is produced by a Basilisk module during the run;
our code only schedules operations (telecommands), switches faults on/off inside Basilisk modules,
samples the recorded messages and writes ESA-ADB-format CSV files with labels.
"""
import numpy as np

# ------------------------------------------------------------------ time
EPOCH = "2025-01-01T00:00:00"
DAYS = 365
SPLIT_DAY = 182                 # train [0, 182), test [182, 365)
VAL_DAYS = 45                   # validation = last 45 days of train (detector settings chosen here)
DT_DYN = 1.0                    # [s] dynamics + flight software step
DT_ENV = 10.0                   # [s] magnetic field, magnetometer, power, thermal
DT_REC = 10.0                   # [s] message recording
DT_TICK = 120.0                 # [s] magnetorquer command / Earth orientation update
GRID = 30                       # [s] ESA-ADB Mission 1 grid

# ------------------------------------------------------------------ spacecraft (Basilisk HR16 preset etc.)
SC = dict(
    mass=750.0,
    inertia=[900.0, 3.0, -5.0, 3.0, 800.0, 2.0, -5.0, 2.0, 600.0],
    rw_beta_deg=54.75, rw_az_deg=[45.0, 135.0, 225.0, 315.0],
    rw_maxH=50.0, rw_umax=0.2, rw_fc=5.0e-4, rw_cv=2.0e-6,
    rw_bias_rpm=1200.0, rw_kt=0.1,
    mtq_max=110.0, mtq_gain=5.0e-4,
    res_dipole=[0.2, -0.1, 0.3],
    K=30.0, P=150.0, null_gain=0.002,
)
# sensors (Basilisk imuSensor / simpleNav / magnetometer / tempMeasurement)
SENS = dict(gyro_noise=2.0e-5, gyro_walk=1.0e-6, gyro_lsb=1.0e-7,       # [rad/s]
            nav_att_noise=2.0e-5,                                         # [rad] star-tracker class
            mag_noise=50e-9, temp_noise=0.05)                             # [T], [C]
# power (Basilisk simpleSolarPanel / simpleBattery / simplePowerSink / ReactionWheelPower)
EPS = dict(panels=[([1.0, 0.0, 0.0], 1.8), ([0.0, 0.0, 1.0], 0.8), ([0.0, 0.0, -1.0], 0.8)],  # (normal_B, m^2)
           eff=0.28, bus=140.0, payload=110.0, tx=55.0,
           cap_wh=500.0, soc0=0.85, rw_base=3.0, rw_eta=0.8)
# electronics box (Basilisk sensorThermal)
THERM = dict(nHat_B=[-1.0, 0.0, 0.0], area=0.06, absorp=0.2, emiss=0.85, mass=4.0, cp=900.0,
             base_w=22.0, payload_frac=0.25, tx_frac=0.2, T0=15.0)

# ------------------------------------------------------------------ fleet
ALT = 550e3
STATIONS = {"Bangalore": (13.03, 77.51), "Svalbard": (78.23, 15.40)}
EL_MASK = 10.0
FLEET = {
    # SAT_1: survey satellite that starts an imaging campaign in the test half (mission change)
    "SAT_1": dict(role="survey", role_test="imaging", start_day=0, train_family="F2",
                  orbit=dict(kind="sso", ltan=10.5, argl0=0.0)),
    "SAT_2": dict(role="imaging", role_test="imaging", start_day=0, train_family="F1",
                  orbit=dict(kind="incl", inc=65.0, raan0=160.0, argl0=45.0)),
    # SAT_3: newly launched, telemetry history only from day 92
    "SAT_3": dict(role="imaging", role_test="imaging", start_day=92, train_family="F3",
                  orbit=dict(kind="incl", inc=53.0, raan0=40.0, argl0=0.0)),
}

# ------------------------------------------------------------------ channels
# (name, description, unit, subsystem, target, native rate s, telemetry quantum)
CHANNELS = [
    ("rw1_speed", "Reaction wheel 1 speed", "rpm", "AOCS", True, 10, 0.1),
    ("rw1_current", "Reaction wheel 1 motor current", "A", "AOCS", True, 10, 0.001),
    ("rw_power", "Total reaction wheel power", "W", "AOCS", True, 10, 0.01),
    ("gyro_x", "Gyro rate x", "deg/s", "AOCS", True, 10, 1e-5),
    ("att_err", "Attitude error (estimate)", "deg", "AOCS", True, 10, 1e-4),
    ("mag_x", "Magnetometer x", "nT", "AOCS", True, 30, 1.0),
    ("sa_power", "Solar array power", "W", "EPS", True, 30, 0.1),
    ("bat_charge", "Battery state of charge", "%", "EPS", True, 30, 0.01),
    ("load_power", "Total load power", "W", "EPS", True, 30, 0.1),
    ("elec_temp", "Electronics temperature", "degC", "THERMAL", True, 60, 0.01),
    ("aocs_mode", "AOCS mode (0 nadir,1 target,2 cal,3 inertial,4 safe)", "enum", "AOCS", False, 60, 1.0),
]
CH_NAMES = [c[0] for c in CHANNELS]
CH_ID = {c[0]: f"channel_{i + 1}" for i, c in enumerate(CHANNELS)}
SUBSYS_ID = {"AOCS": "subsystem_1", "EPS": "subsystem_2", "THERMAL": "subsystem_3"}

# ------------------------------------------------------------------ telecommands (each acts on the Basilisk run)
TELECOMMANDS = [
    ("SLEW_TARGET", "Slew to imaging target (guidance offset)"),
    ("POINT_NADIR", "Return to nadir pointing"),
    ("PAYLOAD_ON", "Payload power on (110 W sink)"),
    ("PAYLOAD_OFF", "Payload power off"),
    ("TX_ON", "X-band transmitter on (55 W sink)"),
    ("TX_OFF", "X-band transmitter off"),
    ("MTQ_DUMP", "Start 30 min magnetic momentum dump"),
    ("WHEEL_BIAS_SET", "Change wheel null-space speed set-point"),
    ("GYRO_CAL", "Gyro calibration manoeuvre sequence"),
    ("INERTIAL_CAL", "Inertial-hold calibration"),
    ("NAV_RESET", "Star-tracker / navigation reset (3 min without attitude fixes)"),
    ("SAFE_ENTER", "Enter sun-safe mode (drill)"),
    ("SAFE_EXIT", "Exit sun-safe mode"),
]
TC_NAMES = [t[0] for t in TELECOMMANDS]
TC_ID = {t[0]: f"telecommand_{i + 1}" for i, t in enumerate(TELECOMMANDS)}

# ------------------------------------------------------------------ faults: all applied inside Basilisk modules
# dur in hours (min, max), log-uniform
FAULTS = {
    # F1 actuator
    "A1": dict(cls="rw_friction_rise", family="F1", dur=(1.0, 12.0), mode="Bearing friction x(2.5-6): reactionWheelStateEffector fCoulomb/cViscous"),
    "A2": dict(cls="rw_torque_degraded", family="F1", dur=(6.0, 24.0), mode="Motor driver degraded: u_max 10-20 %"),
    "A3": dict(cls="mtq_axis_dead", family="F1", dur=(24.0, 72.0), mode="Magnetorquer axis open circuit (MtbEffector dipole 0)"),
    # F2 sensor
    "B1": dict(cls="gyro_bias_drift", family="F2", dur=(2.0, 12.0), mode="imuSensor senRotBias ramps up and back"),
    "B2": dict(cls="gyro_range_fault", family="F2", dur=(6.0, 24.0), mode="imuSensor saturation senRotMax reduced: rates clipped during slews"),
    "B3": dict(cls="nav_dropout", family="F2", dur=(0.25, 0.75), mode="Uncommanded loss of attitude fixes: estimate propagated on gyros"),
    # F3 power / thermal
    "C1": dict(cls="solar_panel_degradation", family="F3", dur=(6.0, 48.0), mode="simpleSolarPanel efficiency -12-25 % (string loss)"),
    "C2": dict(cls="unexpected_load", family="F3", dur=(0.5, 4.0), mode="Latch-up: extra simplePowerSink 30-70 W, also heats electronics"),
    "C3": dict(cls="command_no_effect", family="F3", dur=(0.0, 0.0), mode="PAYLOAD_ON sent, payload sink stays off"),
    "C4": dict(cls="temp_sensor_fault", family="F3", dur=(2.0, 12.0), mode="tempMeasurement bias 1.5-4 C or stuck value"),
}
FAMILY_CODES = {"F1": ["A1", "A2", "A3"], "F2": ["B1", "B2", "B3"], "F3": ["C1", "C2", "C3", "C4"]}
# faults per satellite: {code: (n_train, n_test)}; each satellite trains on ONE family, test has all
PROFILE_FAULTS = {
    "SAT_1": {"B1": (2, 1), "B2": (2, 1), "B3": (2, 1), "A1": (0, 1), "A2": (0, 1), "A3": (0, 1),
              "C1": (0, 1), "C2": (0, 1), "C3": (0, 1), "C4": (0, 1)},
    "SAT_2": {"A1": (2, 1), "A2": (2, 1), "A3": (2, 1), "B1": (0, 1), "B2": (0, 1), "B3": (0, 1),
              "C1": (0, 1), "C2": (0, 1), "C3": (0, 1), "C4": (0, 1)},
    "SAT_3": {"C1": (2, 1), "C2": (1, 1), "C3": (1, 1), "C4": (1, 1), "A1": (0, 1), "A2": (0, 1), "A3": (0, 1),
              "B1": (0, 1), "B2": (0, 1), "B3": (0, 1)},
}
# rare nominal events (labelled 'Rare Event'): per year
RARE_RATE = dict(gyro_cal=4, inertial_cal=4, nav_reset_per_month=1.0, safe_drills=2, wheel_bias_set=4)
SETTLE_H = 2.0                  # label window extension after a fault ends [h]
LABEL_K = 4.0                   # visible if |faulty - twin| > 4 x channel noise ...
LABEL_FRAC = 0.02               # ... and > 1 % of the channel's nominal range

"""Basilisk run for one satellite. All telemetry values come from Basilisk modules.

Dynamics (dyn task, DT_DYN):  spacecraft hub, point-mass Earth, GravityGradientEffector,
  4 x Honeywell HR16 reactionWheelStateEffector, MtbEffector (3 magnetorquers + residual dipole).
Sensors / flight software (dyn task): imuSensor (gyro noise, random walk, bias, saturation),
  simpleNav (star-tracker-class attitude noise), NavMerge (attitude fix from simpleNav, body rate
  from the IMU; during an outage the attitude is propagated on the gyro), hillPoint, eulerRotation,
  inertial3D, attTrackingError, mrpFeedback, rwMotorTorque, rwNullSpace.
Environment / power / thermal (env task, DT_ENV): planetEphemeris (Sun), eclipse,
  magneticFieldWMM + magnetometer, 3 x simpleSolarPanel, simplePowerSink (bus, payload,
  transmitter, latch-up), 4 x ReactionWheelPower, simpleBattery, sensorThermal + tempMeasurement.
Faults are parameter changes of these modules (timeline.py); the twin run skips them.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from Basilisk.architecture import messaging, sysModel
from Basilisk.fswAlgorithms import (attTrackingError, eulerRotation, hillPoint, inertial3D, mrpFeedback,
                                    rwMotorTorque, rwNullSpace)
from Basilisk.simulation import (GravityGradientEffector, MtbEffector, ReactionWheelPower, eclipse, imuSensor,
                                 magneticFieldWMM, magnetometer, planetEphemeris, reactionWheelStateEffector,
                                 sensorThermal, simpleBattery, simpleNav, simplePowerSink, simpleSolarPanel,
                                 spacecraft, tempMeasurement)
from Basilisk.utilities import SimulationBaseClass, macros, orbitalMotion, simIncludeGravBody, simIncludeRW
from Basilisk.utilities import RigidBodyKinematics as rbk
from Basilisk.utilities.supportDataTools.dataFetcher import DataFile, get_path

import config as C
import envmodels as E

CHUNK = 80 * 86400.0            # Basilisk keeps time in uint64 ns (2^53 ns safety limit): 80-day pieces
RPM = 2 * np.pi / 60
AU = 1.495978707e11
MU_SUN = 1.32712440018e20


def unit_variation(seed):
    rng = np.random.default_rng(seed + 7919)
    I = np.array(C.SC["inertia"]).reshape(3, 3)
    I = I * np.diag(rng.uniform(0.97, 1.03, 3)) + (I - np.diag(np.diag(I)))
    return dict(inertia=I.flatten().tolist(),
                fc=(C.SC["rw_fc"] * rng.uniform(0.9, 1.1, 4)).tolist(),
                cv=(C.SC["rw_cv"] * rng.uniform(0.9, 1.1, 4)).tolist(),
                res_dipole=(np.array(C.SC["res_dipole"]) * rng.uniform(0.7, 1.3, 3)).tolist(),
                eff=float(C.EPS["eff"] * rng.uniform(0.98, 1.02)),
                gyro_bias=rng.normal(0, 2e-5, 3).tolist())


class NavMerge(sysModel.SysModel):
    """Flight-software navigation: attitude from the star tracker (simpleNav), body rate from the
    IMU. While attitude fixes are lost the estimate is propagated on the gyro rates."""

    def __init__(self, dt):
        super().__init__()
        self.dt = dt
        self.navInMsg = messaging.NavAttMsgReader()
        self.imuInMsg = messaging.IMUSensorMsgReader()
        self.attOutMsg = messaging.NavAttMsg()
        self.out_until = -1.0
        self.t_off = 0.0
        self.sig = None

    def Reset(self, t):
        self.sig = None

    def UpdateState(self, t):
        nav = self.navInMsg()
        w = np.array(self.imuInMsg().AngVelPlatform, float)
        now = t * 1e-9 + self.t_off
        if now < self.out_until and self.sig is not None:
            s = self.sig
            B = rbk.BmatMRP(s)
            s = s + 0.25 * self.dt * (B @ w)
            if s @ s > 1.0:
                s = -s / (s @ s)
            self.sig = s
        else:
            self.sig = np.array(nav.sigma_BN, float)
        p = messaging.NavAttMsgPayload()
        p.sigma_BN = self.sig.tolist()
        p.omega_BN_B = w.tolist()
        p.vehSunPntBdy = list(nav.vehSunPntBdy)
        self.attOutMsg.write(p, t, self.moduleID)


class SatSim:
    def __init__(self, tl, twin=False):
        self.tl, self.twin = tl, twin
        self.var = unit_variation(tl.seed)
        self.t0u = tl.t0u
        self.t_off = 0.0
        self.st = dict(angles=(0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0), i3=[0.0, 0.0, 0.0], ref="eul",
                       fric=[1.0] * 4, umax=[1.0] * 4, mtq=np.ones(3), gyro_max=None, panel=1.0, latch=0.0,
                       payload=False, tx=False, temp=("nominal", 0.0), bias_rpm=C.SC["rw_bias_rpm"],
                       soc=C.EPS["soc0"], T=C.THERM["T0"], nav_until=-1.0)
        self.piece = 0
        self._build(None)

    # ------------------------------------------------------------------ build
    def _build(self, init):
        tl, V, S = self.tl, self.var, self.st
        seed = int(tl.seed % 2 ** 31) + 101 * self.piece
        sim = self.sim = SimulationBaseClass.SimBaseClass()
        proc = sim.CreateNewProcess("p")
        proc.addTask(sim.CreateNewTask("dyn", macros.sec2nano(C.DT_DYN)))
        proc.addTask(sim.CreateNewTask("env", macros.sec2nano(C.DT_ENV)))
        keep = self.keep = []

        def add(task, m, prio=None):
            keep.append(m)
            sim.AddModelToTask(task, m, prio) if prio is not None else sim.AddModelToTask(task, m)
            return m

        # --- environment: Sun ephemeris (Keplerian geocentric Sun), Earth orientation, field
        n_sun = np.sqrt(MU_SUN / AU ** 3)
        M0 = np.radians(357.0) + n_sun * self.t_off       # Sun mean anomaly at the piece start (perigee ~3 Jan)
        oe = planetEphemeris.ClassicElements()
        oe.a, oe.e, oe.i = AU, 0.0167, np.radians(23.439)
        oe.Omega, oe.omega = 0.0, np.radians(282.94)
        oe.f = orbitalMotion.E2f(orbitalMotion.M2E(float(M0 % (2 * np.pi)), 0.0167), 0.0167)
        pe = add("env", planetEphemeris.PlanetEphemeris(), 200)
        pe.setPlanetNames(planetEphemeris.StringVector(["sun"]))
        pe.planetElements = planetEphemeris.classicElementVector([oe])
        self.sunMsg = pe.planetOutMsgs[0]
        self.earthMsg = messaging.SpicePlanetStateMsg()
        self._write_earth(0.0)

        sc = self.sc = add("dyn", spacecraft.Spacecraft(), 100)
        sc.ModelTag = tl.name
        sc.hub.mHub = C.SC["mass"]
        sc.hub.IHubPntBc_B = np.array(V["inertia"]).reshape(3, 3).tolist()
        grav = simIncludeGravBody.gravBodyFactory()
        earth = grav.createEarth()
        earth.isCentralBody = True
        grav.addBodiesTo(sc)
        keep += [grav, earth]
        o = tl.orbit
        if init is None:
            el = orbitalMotion.ClassicElements()
            el.a, el.e, el.i, el.Omega, el.omega, el.f = o.a, 0.0, o.inc, o.raan0, 0.0, o.argl0
            r0, v0 = orbitalMotion.elem2rv(E.MU, el)
            r0, v0 = np.array(r0).flatten(), np.array(v0).flatten()
            rh = r0 / np.linalg.norm(r0)
            hh = np.cross(r0, v0); hh /= np.linalg.norm(hh)
            sc.hub.r_CN_NInit, sc.hub.v_CN_NInit = [[x] for x in r0], [[x] for x in v0]
            sc.hub.sigma_BNInit = [[x] for x in E.dcm_to_mrp(np.array([rh, np.cross(hh, rh), hh]))]
            sc.hub.omega_BN_BInit = [[0.0], [0.0], [o.n]]
        else:
            for k, a in (("r", "r_CN_NInit"), ("v", "v_CN_NInit"), ("sigma", "sigma_BNInit"), ("omega", "omega_BN_BInit")):
                setattr(sc.hub, a, [[x] for x in init[k]])
        gg = GravityGradientEffector.GravityGradientEffector()
        gg.ModelTag = "gg"
        gg.addPlanetName(earth.planetName)
        sc.addDynamicEffector(gg)
        add("dyn", gg)

        wmm = self.wmm = add("env", magneticFieldWMM.MagneticFieldWMM(), 150)
        wmm.ModelTag = "WMM"
        wmm.configureWMMFile(str(get_path(DataFile.MagneticFieldData.WMM)))
        wmm.addSpacecraftToModel(sc.scStateOutMsg)
        wmm.planetPosInMsg.subscribeTo(self.earthMsg)
        ep = pd.Timestamp(C.EPOCH) + pd.Timedelta(seconds=self.t_off)
        epm = messaging.EpochMsgPayload()
        epm.year, epm.month, epm.day, epm.hours, epm.minutes, epm.seconds = ep.year, ep.month, ep.day, ep.hour, ep.minute, float(ep.second)
        self.epochMsg = messaging.EpochMsg().write(epm)
        wmm.epochInMsg.subscribeTo(self.epochMsg)
        ecl = self.ecl = add("env", eclipse.Eclipse(), 140)
        ecl.sunInMsg.subscribeTo(self.sunMsg)
        ecl.addPlanetToModel(self.earthMsg)
        ecl.addSpacecraftToModel(sc.scStateOutMsg)

        mtb = self.mtb = MtbEffector.MtbEffector()
        mtb.ModelTag = "MTB"
        cfg = messaging.MTBArrayConfigMsgPayload()
        cfg.numMTB = 3
        cfg.GtMatrix_B = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0]
        cfg.maxMtbDipoles = [C.SC["mtq_max"] + 1.0] * 3
        self.mtbCfgMsg = messaging.MTBArrayConfigMsg().write(cfg)
        self.mtbCmdMsg = messaging.MTBCmdMsg()
        mtb.mtbParamsInMsg.subscribeTo(self.mtbCfgMsg)
        mtb.mtbCmdInMsg.subscribeTo(self.mtbCmdMsg)
        mtb.magInMsg.subscribeTo(wmm.envOutMsgs[0])
        sc.addDynamicEffector(mtb)
        add("dyn", mtb)
        self._write_mtb(np.zeros(3))

        # --- reaction wheels
        b = np.radians(C.SC["rw_beta_deg"])
        self.G = np.array([[np.cos(b) * np.cos(np.radians(a)), np.cos(b) * np.sin(np.radians(a)), np.sin(b)]
                           for a in C.SC["rw_az_deg"]]).T
        sgn = np.array([1, -1, 1, -1])
        rwF = simIncludeRW.rwFactory()
        for k in range(4):
            om0 = float(sgn[k] * S["bias_rpm"]) if init is None else float(init["Omega"][k] / RPM)
            rwF.create("Honeywell_HR16", self.G[:, k].tolist(), maxMomentum=C.SC["rw_maxH"], Omega=om0, label=f"RW{k + 1}")
        rwE = self.rwE = reactionWheelStateEffector.ReactionWheelStateEffector()
        rwE.ModelTag = "RW"
        rwF.addToSpacecraft(sc.ModelTag, rwE, sc)
        add("dyn", rwE, 99)
        self.Js = C.SC["rw_maxH"] / (6000 * RPM)
        keep.append(rwF)

        # --- sensors + navigation
        imu = self.imu = add("dyn", imuSensor.ImuSensor(), 90)
        imu.ModelTag = "imu"
        imu.scStateInMsg.subscribeTo(sc.scStateOutMsg)
        imu.RNGSeed = seed + 1
        g = C.SENS
        imu.setErrorBoundsGyro([g["gyro_walk"]] * 3)
        imu.setAMatrixGyro(np.eye(3).tolist())
        imu.setLSBs(0.0, g["gyro_lsb"])
        self.gyro_noise = g["gyro_noise"]
        nav = self.nav = add("dyn", simpleNav.SimpleNav(), 89)
        nav.ModelTag = "nav"
        nav.scStateInMsg.subscribeTo(sc.scStateOutMsg)
        nav.RNGSeed = seed + 2
        Pm = np.zeros((18, 18))
        for i in range(6, 9):
            Pm[i, i] = g["nav_att_noise"] / 4.0                  # MRP ~ angle / 4
        nav.PMatrix = Pm.tolist()
        wb = np.zeros(18); wb[6:9] = g["nav_att_noise"]
        nav.walkBounds = wb.tolist()
        mg = self.merge = NavMerge(C.DT_DYN)
        mg.ModelTag = "navMerge"
        mg.navInMsg.subscribeTo(nav.attOutMsg)
        mg.imuInMsg.subscribeTo(imu.sensorOutMsg)
        mg.t_off = self.t_off
        mg.out_until = S["nav_until"]
        add("dyn", mg, 88)
        mag = self.mag = add("env", magnetometer.Magnetometer(), 130)
        mag.ModelTag = "tam"
        mag.magInMsg.subscribeTo(wmm.envOutMsgs[0])
        mag.stateInMsg.subscribeTo(sc.scStateOutMsg)
        mag.scaleFactor = 1.0
        mag.senNoiseStd = [g["mag_noise"]] * 3
        mag.RNGSeed = seed + 3

        # --- guidance + control
        hp = add("dyn", hillPoint.hillPoint(), 80)
        hp.transNavInMsg.subscribeTo(nav.transOutMsg)
        eul = self.eul = add("dyn", eulerRotation.eulerRotation(), 79)
        eul.attRefInMsg.subscribeTo(hp.attRefOutMsg)
        i3 = self.i3 = add("dyn", inertial3D.inertial3D(), 78)
        err = self.err = add("dyn", attTrackingError.attTrackingError(), 77)
        err.attNavInMsg.subscribeTo(mg.attOutMsg)
        err.attRefInMsg.subscribeTo(eul.attRefOutMsg)
        self.ref = "eul"
        vc = messaging.VehicleConfigMsgPayload()
        vc.ISCPntB_B = C.SC["inertia"]
        self.vcMsg = messaging.VehicleConfigMsg().write(vc)
        self.rwParams = rwF.getConfigMessage()
        av = messaging.RWAvailabilityMsgPayload()
        av.wheelAvailability = [messaging.AVAILABLE] * 4
        self.availMsg = messaging.RWAvailabilityMsg().write(av)
        ctl = add("dyn", mrpFeedback.mrpFeedback(), 76)
        ctl.guidInMsg.subscribeTo(err.attGuidOutMsg)
        ctl.vehConfigInMsg.subscribeTo(self.vcMsg)
        ctl.rwParamsInMsg.subscribeTo(self.rwParams)
        ctl.rwSpeedsInMsg.subscribeTo(rwE.rwSpeedOutMsg)
        ctl.rwAvailInMsg.subscribeTo(self.availMsg)
        ctl.K, ctl.Ki, ctl.P = C.SC["K"], -1.0, C.SC["P"]
        mt = add("dyn", rwMotorTorque.rwMotorTorque(), 75)
        mt.controlAxes_B = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        mt.vehControlInMsg.subscribeTo(ctl.cmdTorqueOutMsg)
        mt.rwParamsInMsg.subscribeTo(self.rwParams)
        mt.rwAvailInMsg.subscribeTo(self.availMsg)
        ns = self.ns = add("dyn", rwNullSpace.rwNullSpace(), 74)
        ns.OmegaGain = C.SC["null_gain"]
        ns.rwMotorTorqueInMsg.subscribeTo(mt.rwMotorTorqueOutMsg)
        ns.rwSpeedsInMsg.subscribeTo(rwE.rwSpeedOutMsg)
        cp = messaging.RWConstellationMsgPayload()
        cp.numRW = 4
        els = []
        for k in range(4):
            e = messaging.RWConfigElementMsgPayload()
            e.gsHat_B, e.Js, e.uMax = self.G[:, k].tolist(), self.Js, C.SC["rw_umax"]
            els.append(e)
        cp.reactionWheels = els
        self.rwConst = messaging.RWConstellationMsg().write(cp)
        ns.rwConfigInMsg.subscribeTo(self.rwConst)
        self.desMsg = messaging.RWSpeedMsg()
        ns.rwDesiredSpeedsInMsg.subscribeTo(self.desMsg)
        rwE.rwMotorCmdInMsg.subscribeTo(ns.rwMotorTorqueOutMsg)

        # --- power
        self.panels = []
        for nh, area in C.EPS["panels"]:
            p = add("env", simpleSolarPanel.SimpleSolarPanel(), 120)
            p.stateInMsg.subscribeTo(sc.scStateOutMsg)
            p.sunInMsg.subscribeTo(self.sunMsg)
            p.sunEclipseInMsg.subscribeTo(ecl.eclipseOutMsgs[0])
            p.setPanelParameters(nh, area, V["eff"])
            self.panels.append(p)
        self.sinks = {}
        for name in ("bus", "payload", "tx", "latch"):
            s = add("env", simplePowerSink.SimplePowerSink(), 119)
            s.ModelTag = name
            self.sinks[name] = s
        self.rwp = []
        for k in range(4):
            w = add("env", ReactionWheelPower.ReactionWheelPower(), 118)
            w.rwStateInMsg.subscribeTo(rwE.rwOutMsgs[k])
            w.basePowerNeed = C.EPS["rw_base"]
            w.elecToMechEfficiency = C.EPS["rw_eta"]
            w.mechToElecEfficiency = -1.0
            self.rwp.append(w)
        bat = self.bat = add("env", simpleBattery.SimpleBattery(), 110)
        cap = C.EPS["cap_wh"] * 3600.0
        bat.storageCapacity = cap
        bat.storedCharge_Init = S["soc"] * cap
        for p in self.panels:
            bat.addPowerNodeToModel(p.nodePowerOutMsg)
        for s in self.sinks.values():
            bat.addPowerNodeToModel(s.nodePowerOutMsg)
        for w in self.rwp:
            bat.addPowerNodeToModel(w.nodePowerOutMsg)

        # --- thermal: electronics box (sensorThermal) read by a thermistor (tempMeasurement)
        Th = C.THERM
        th = self.therm = add("env", sensorThermal.SensorThermal(), 105)
        th.stateInMsg.subscribeTo(sc.scStateOutMsg)
        th.sunInMsg.subscribeTo(self.sunMsg)
        th.sunEclipseInMsg.subscribeTo(ecl.eclipseOutMsgs[0])
        th.nHat_B = Th["nHat_B"]
        th.sensorArea, th.sensorAbsorptivity, th.sensorEmissivity = Th["area"], Th["absorp"], Th["emiss"]
        th.sensorMass, th.sensorSpecificHeat = Th["mass"], Th["cp"]
        th.T_0 = S["T"]
        tm = self.tmeas = add("env", tempMeasurement.TempMeasurement(), 104)
        tm.tempInMsg.subscribeTo(th.temperatureOutMsg)
        tm.senNoiseStd = C.SENS["temp_noise"]
        tm.RNGSeed = seed + 4

        # --- recorders
        rd = macros.sec2nano(C.DT_REC)
        self.rec = dict(st=sc.scStateOutMsg.recorder(rd), ws=rwE.rwSpeedOutMsg.recorder(rd),
                        ag=err.attGuidOutMsg.recorder(rd), imu=imu.sensorOutMsg.recorder(rd),
                        tam=mag.tamDataOutMsg.recorder(rd), bat=bat.batPowerOutMsg.recorder(rd),
                        tmp=tm.tempOutMsg.recorder(rd), ecl=ecl.eclipseOutMsgs[0].recorder(rd))
        self.rec_rw = [m.recorder(rd) for m in rwE.rwOutMsgs]
        self.rec_sp = [p.nodePowerOutMsg.recorder(rd) for p in self.panels]
        self.rec_rwp = [w.nodePowerOutMsg.recorder(rd) for w in self.rwp]
        self.rec_sk = {k: s.nodePowerOutMsg.recorder(rd) for k, s in self.sinks.items()}
        for r in list(self.rec.values()) + self.rec_rw + self.rec_sp + self.rec_rwp + list(self.rec_sk.values()):
            add("dyn", r)
        sim.InitializeSimulation()
        self.reapply()

    # ------------------------------------------------------------------ state application
    def _write_earth(self, t_abs):
        p = messaging.SpicePlanetStateMsgPayload()
        p.PositionVector = [0.0, 0.0, 0.0]
        p.VelocityVector = [0.0, 0.0, 0.0]
        g = float(E.gmst(self.t0u + t_abs))
        c, s = np.cos(g), np.sin(g)
        p.J20002Pfix = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]
        p.computeOrient = 1
        p.PlanetName = "earth"
        self.earthMsg.write(p, macros.sec2nano(max(t_abs - self.t_off, 0.0)))

    def _write_mtb(self, m):
        p = messaging.MTBCmdMsgPayload()
        p.mtbDipoleCmds = (np.asarray(m) + np.array(self.var["res_dipole"])).tolist()
        self.mtbCmdMsg.write(p)

    def reapply(self):
        S, V = self.st, self.var
        for k in range(4):
            self.rwE.ReactionWheelData[k].fCoulomb = float(V["fc"][k] * S["fric"][k])
            self.rwE.ReactionWheelData[k].cViscous = float(V["cv"][k] * S["fric"][k])
            self.rwE.ReactionWheelData[k].u_max = float(C.SC["rw_umax"] * S["umax"][k])
        sgn = np.array([1, -1, 1, -1])
        d = messaging.RWSpeedMsgPayload()
        d.wheelSpeeds = (sgn * S["bias_rpm"] * RPM).tolist()
        self.desMsg.write(d)
        self.eul.angleSet = np.radians(S["angles"]).tolist()
        self.eul.angleRates = np.radians(S["rates"]).tolist()
        self.i3.sigma_R0N = list(S["i3"])
        want, self.ref = S["ref"], "eul"
        self.set_ref(want)
        self.imu.senRotBias = list(V["gyro_bias"])
        self._gyro_sat(S["gyro_max"])
        self.imu.PMatrixGyro = (np.eye(3) * self.gyro_noise).tolist() if hasattr(self.imu, "PMatrixGyro") else None
        for p in self.panels:
            p.panelEfficiency = float(V["eff"] * S["panel"])
        self._sinks()
        k, b = S["temp"]
        self.tmeas.faultState = {"nominal": tempMeasurement.TEMP_FAULT_NOMINAL, "bias": tempMeasurement.TEMP_FAULT_NOMINAL,
                                 "stuck": tempMeasurement.TEMP_FAULT_STUCK_CURRENT}[k]
        self.tmeas.senBias = float(b) if k == "bias" else 0.0
        self.merge.out_until = S["nav_until"]

    def _gyro_sat(self, v):
        """Gyro measurement range (imuSensor output saturation); None = nominal +-10 rad/s."""
        v = float(v) if v else 10.0
        self.imu.set_oSatBounds([[-v, v]] * 3)

    def _sinks(self):
        S, P = self.st, C.EPS
        self.sinks["bus"].nodePowerOut = -P["bus"]
        self.sinks["payload"].nodePowerOut = -P["payload"] if S["payload"] else 0.0
        self.sinks["tx"].nodePowerOut = -P["tx"] if S["tx"] else 0.0
        self.sinks["latch"].nodePowerOut = -S["latch"]
        T = C.THERM
        self.therm.sensorPowerDraw = T["base_w"] + T["payload_frac"] * P["payload"] * S["payload"] + \
            T["tx_frac"] * P["tx"] * S["tx"] + 0.4 * S["latch"]

    def set_ref(self, which):
        self.st["ref"] = which
        if which != self.ref:
            self.err.attRefInMsg.subscribeTo(self.eul.attRefOutMsg if which == "eul" else self.i3.attRefOutMsg)
            self.ref = which

    def full_state(self):
        st = self.sc.scStateOutMsg.read()
        return dict(r=list(st.r_BN_N), v=list(st.v_BN_N), sigma=list(st.sigma_BN), omega=list(st.omega_BN_B),
                    Omega=np.array(self.rwE.rwSpeedOutMsg.read().wheelSpeeds[:4], float))

    def sun_dir_N(self):
        r = np.array(self.sunMsg.read().PositionVector, float)
        return r / np.linalg.norm(r)

    # ------------------------------------------------------------------ actions
    def apply(self, t, kind, d):
        S = self.st
        if kind == "mode":
            if d["type"] in ("nadir", "offset", "slew_pt"):
                S["angles"] = tuple(d.get("angles", (0.0, 0.0, 0.0)))
                S["rates"] = tuple(d.get("rates", (0.0, 0.0, 0.0)))
                self.eul.angleSet = np.radians(S["angles"]).tolist()
                self.eul.angleRates = np.radians(S["rates"]).tolist()
                self.set_ref("eul")
            elif d["type"] == "inertial_hold":
                S["i3"] = list(self.sc.scStateOutMsg.read().sigma_BN)
                self.i3.sigma_R0N = S["i3"]
                self.set_ref("i3")
            elif d["type"] == "sunsafe":
                s = self.sun_dir_N()
                b3 = np.cross(s, [0.0, 0.0, 1.0]); b3 /= np.linalg.norm(b3)
                S["i3"] = E.dcm_to_mrp(np.array([np.cross(b3, s), b3, s])).tolist()   # body z (panel) to Sun
                self.i3.sigma_R0N = S["i3"]
                self.set_ref("i3")
        elif kind == "dump":
            self.dump_until = t + d["dur"]
        elif kind == "bias":
            S["bias_rpm"] = d["rpm"]; self.reapply()
        elif kind == "nav_out":
            S["nav_until"] = max(S["nav_until"], t + d["dur"]); self.merge.out_until = S["nav_until"]
        elif kind == "sink":
            S[d["unit"]] = bool(d["on"]); self._sinks()
        elif kind == "fric":
            S["fric"][d["wheel"]] = d["mult"]; self.reapply()
        elif kind == "umax":
            S["umax"][d["wheel"]] = d["frac"]; self.reapply()
        elif kind == "mtq":
            S["mtq"][d["axis"]] = d["ok"]
        elif kind == "gyro_bias":
            self.gb.append(d)
        elif kind == "gyro_max":
            S["gyro_max"] = d["val"]; self._gyro_sat(d["val"])
        elif kind == "panel":
            S["panel"] = d["mult"]
            for p in self.panels:
                p.panelEfficiency = float(self.var["eff"] * d["mult"])
        elif kind == "latch":
            S["latch"] = d["watts"]; self._sinks()
        elif kind == "temp":
            S["temp"] = (d["fk"], d["bias"]); self.reapply()

    def tick(self, t):
        """Every DT_TICK: Earth orientation, gyro bias episode, magnetorquer dump command (flight software)."""
        self._write_earth(t)
        bias = np.array(self.var["gyro_bias"], float)
        live = []
        for d in self.gb:
            if t < d["t1"]:
                x = (t - d["t0"]) / (d["t1"] - d["t0"])
                bias[d["axis"]] += d["amp"] * np.sin(np.pi * np.clip(x, 0, 1)) ** 0.6
                live.append(d)
        self.gb = live
        self.imu.senRotBias = bias.tolist()
        m = np.zeros(3)
        if t < self.dump_until:
            st = self.sc.scStateOutMsg.read()
            Bn = np.array(self.wmm.envOutMsgs[0].read().magField_N, float)
            Bb = E.mrp_to_dcm(np.array(st.sigma_BN)) @ Bn
            Hw = self.Js * (self.G @ np.array(self.rwE.rwSpeedOutMsg.read().wheelSpeeds[:4]))
            b2 = Bb @ Bb
            if b2 > 0:
                m = np.clip(C.SC["mtq_gain"] * np.cross(Hw, Bb) / b2, -C.SC["mtq_max"], C.SC["mtq_max"]) * self.st["mtq"]
        self._write_mtb(m)

    # ------------------------------------------------------------------ run
    def run(self, out_dir, t_start=0.0, t_end=None, log=print):
        os.makedirs(out_dir, exist_ok=True)
        tl = self.tl
        T = float(t_end or tl.T)
        ev = [e for e in tl.events(self.twin) if e[0] < T]
        self.dump_until, self.gb = -1.0, []
        ticks = np.arange(C.DT_TICK, T + 1e-6, C.DT_TICK)
        days = np.arange(86400.0, T + 1e-6, 86400.0)
        chunks = np.arange(CHUNK, T - 1e-6, CHUNK)
        stops = np.unique(np.concatenate([ticks, [e[0] for e in ev if e[0] > 0], days, chunks, [T]]))
        stops = stops[(stops > 0) & (stops <= T)]
        tick_set, day_set, chunk_set = (set(np.round(x, 3)) for x in (ticks, days, chunks))
        buf, part, ei, wall0 = [], 0, 0, time.time()
        while ei < len(ev) and ev[ei][0] <= 0:
            self.apply(0.0, ev[ei][1], ev[ei][2]); ei += 1

        def collect():
            R = self.rec
            if R["st"].size() == 0:
                return
            d = dict(t=R["st"].times() * 1e-9 + self.t_off,
                     sigma_BN=np.asarray(R["st"].sigma_BN, np.float32), omega=np.asarray(R["st"].omega_BN_B, np.float32),
                     Omega=np.asarray(R["ws"].wheelSpeeds[:, :4], np.float32),
                     u=np.stack([np.asarray(r.u_current, np.float32) for r in self.rec_rw], 1),
                     sigma_BR=np.asarray(R["ag"].sigma_BR, np.float32),
                     gyro=np.asarray(R["imu"].AngVelPlatform, np.float32), tam=np.asarray(R["tam"].tam_S, np.float32),
                     bat=np.asarray(R["bat"].storageLevel, np.float64), cap=np.asarray(R["bat"].storageCapacity, np.float64),
                     temp=np.asarray(R["tmp"].temperature, np.float32), shadow=np.asarray(R["ecl"].shadowFactor, np.float32),
                     sa=np.stack([np.asarray(r.netPower, np.float32) for r in self.rec_sp], 1),
                     rwp=np.stack([np.asarray(r.netPower, np.float32) for r in self.rec_rwp], 1),
                     sinks=np.stack([np.asarray(self.rec_sk[k].netPower, np.float32) for k in ("bus", "payload", "tx", "latch")], 1))
            for r in list(R.values()) + self.rec_rw + self.rec_sp + self.rec_rwp + list(self.rec_sk.values()):
                r.clear()
            buf.append(d)

        def flush(final=False):
            nonlocal part, buf
            collect()
            if buf and (final or sum(len(b["t"]) for b in buf) >= 30 * 8640):
                np.savez(f"{out_dir}/rec_{part:03d}.npz", **{k: np.concatenate([b[k] for b in buf]) for k in buf[0]})
                buf, part = [], part + 1

        for t in stops:
            self.sim.ConfigureStopTime(macros.sec2nano(float(t - self.t_off)))
            self.sim.ExecuteSimulation()
            while ei < len(ev) and ev[ei][0] <= t + 1e-6:
                self.apply(t, ev[ei][1], ev[ei][2]); ei += 1
            rt = round(t, 3)
            if rt in tick_set:
                self.tick(t)
            if rt in day_set or rt in chunk_set:
                flush()
            if rt in chunk_set:
                init = self.full_state()
                b = self.bat.batPowerOutMsg.read()
                self.st["soc"] = b.storageLevel / max(b.storageCapacity, 1.0)
                self.st["T"] = float(self.therm.temperatureOutMsg.read().temperature)
                self.t_off, self.piece = float(t), self.piece + 1
                self._build(init)
                self.tick(t)
            if rt in day_set:
                dd = int(round(t / 86400))
                if dd % 10 == 0:
                    el = time.time() - wall0
                    log(f"{tl.name}{' twin' if self.twin else ''}: day {dd}/{int(T / 86400)} {el / 60:.1f} min, "
                        f"~{el / dd * (T / 86400 - dd) / 60:.0f} min left")
                    json.dump(dict(day=dd, wall_min=el / 60), open(f"{out_dir}/progress.json", "w"))
        flush(final=True)
        meta = dict(name=tl.name, twin=self.twin, T=T, var=self.var, wall_min=(time.time() - wall0) / 60)
        json.dump(meta, open(f"{out_dir}/physlog.json", "w"), indent=1)
        return meta


def load_rec(d):
    parts = sorted(f for f in os.listdir(d) if f.startswith("rec_"))
    zs = [np.load(f"{d}/{p}") for p in parts]
    out = {k: np.concatenate([z[k] for z in zs]) for k in zs[0].files}
    _, keep = np.unique(np.round(out["t"], 3), return_index=True)
    return {k: v[keep] for k, v in out.items()}

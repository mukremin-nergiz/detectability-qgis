"""One question, one answer: describe a target and a survey, get the modelled response and a detectability assessment
for each method, with every input needed to reproduce it.

    >>> from detectability import evaluate
    >>> report = evaluate({"shape": "sphere", "depth_top": 15, "size": 20, "material": "air", "host": "limestone"},
    ...                   {"latitude": 39.75, "longitude": 37.02, "date": "2026-07-01"})
    >>> print(report.summary())

The website, the ChatGPT/Claude app and the generated scripts all call this function, so they give the same numbers.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import numbers
import re
from dataclasses import MISSING, asdict, dataclass, field, fields, replace

import numpy as np

from . import __version__, detect, ert, gpr, gravity, igrf, magnetics, rocks
from .constants import SI_TO_UGAL

METHODS = ("gravity", "magnetic", "gradient", "gpr", "ert")   # gradient: magnetic vertical gradient; gpr: ground-penetrating
# radar; ert: electrical resistivity tomography (needs pyGIMLi or an ERT service)
DEFAULT_METHODS = ("gravity", "magnetic")

SHAPES: dict[str, str] = {
    "sphere": "Sphere (cavity, boulder, buried object). size = diameter.",
    "horizontal_cylinder": "Horizontal cylinder crossing the profile at right angles (tunnel, pipe, gallery). size = diameter.",
    "vertical_cylinder": "Vertical cylinder (shaft, well, sinkhole pipe). size = diameter; needs depth_bottom.",
    "prism": "Rectangular block (room, foundation, tank). size = width along the profile, length = extent across it "
             "(default: size); needs depth_bottom.",
    "dyke": "Dyke, wall or filled trench crossing the profile. size = width; needs depth_bottom; optional dip.",
    "contact": "Vertical contact (fault, edge of a fill or of a rock unit); the target material lies on the +x side. "
               "Needs depth_bottom; size is not used.",
}
NEEDS_BOTTOM = {"vertical_cylinder", "prism", "dyke", "contact"}
NEEDS_SIZE = set(SHAPES) - {"contact"}
TWO_D = {"horizontal_cylinder", "dyke", "contact"}


@dataclass
class Target:
    shape: str
    depth_top: float                      # m below ground to the top of the target
    size: float | None = None             # m, see SHAPES
    depth_bottom: float | None = None     # m, see NEEDS_BOTTOM
    length: float | None = None           # m, prism extent across the profile
    dip: float = 90.0                     # degrees from horizontal, dyke only
    material: str = "air"                 # what the target is made of (fill), see rocks
    host: str = "limestone"               # surrounding material
    density_contrast: float | None = None          # kg/m^3, overrides the material tables
    susceptibility_contrast: float | None = None   # SI, overrides the material tables
    # Remanent magnetisation of the target (magnetic and gradient), added to the induced one. All three together.
    remanence: float | None = None                 # A/m, intensity
    remanence_inclination: float | None = None     # degrees, positive downwards
    remanence_declination: float | None = None     # degrees east of north
    # Or, instead of the vector: the Koenigsberger ratio Q, remanent over induced magnetisation, taken along the
    # present field. No value is assumed for any material.
    koenigsberger_ratio: float | None = None
    permittivity: float | None = None              # relative, of the target (GPR); overrides the material table
    conductivity: float | None = None              # mS/m, of the target (GPR)
    host_permittivity: float | None = None         # relative, of the host (GPR)
    host_conductivity: float | None = None         # mS/m, of the host (GPR)
    resistivity: float | None = None               # ohm m, of the target (ERT); overrides the material table
    host_resistivity: float | None = None          # ohm m, of the host (ERT)

    def validate(self) -> None:
        if self.shape not in SHAPES:
            raise ValueError(f"unknown shape {self.shape!r}; choose from {', '.join(SHAPES)}")
        if self.depth_top < 0:
            raise ValueError("depth_top must be zero or positive")
        if self.shape in NEEDS_SIZE and not (self.size and self.size > 0):
            raise ValueError(f"{self.shape} needs a positive size")
        if self.shape in NEEDS_BOTTOM and not (self.depth_bottom and self.depth_bottom > self.depth_top):
            raise ValueError(f"{self.shape} needs depth_bottom greater than depth_top")
        if self.shape in ("sphere", "horizontal_cylinder") and self.depth_top <= 0:
            raise ValueError(f"{self.shape} must be buried: depth_top > 0")
        if self.length is not None and self.length <= 0:
            raise ValueError("length must be positive")
        if self.shape == "dyke" and not 0 < self.dip < 180:
            raise ValueError("dip must be within (0, 180) degrees")
        vector = (self.remanence, self.remanence_inclination, self.remanence_declination)
        if any(v is not None for v in vector):
            if any(v is None for v in vector):
                raise ValueError("a remanent magnetisation needs all three: remanence (A/m), remanence_inclination "
                                 "and remanence_declination (degrees)")
            if self.remanence < 0:
                raise ValueError("remanence is an intensity and must be zero or positive; its direction is given by "
                                 "remanence_inclination and remanence_declination")
            if not -90 <= self.remanence_inclination <= 90:
                raise ValueError("remanence_inclination must be within [-90, 90]")
            if not -180 <= self.remanence_declination <= 360:
                raise ValueError("remanence_declination must be within [-180, 360]")
            if self.koenigsberger_ratio is not None:
                raise ValueError("give the remanent magnetisation either as a vector (remanence, remanence_inclination, "
                                 "remanence_declination) or as koenigsberger_ratio, not both")
        if self.koenigsberger_ratio is not None and self.koenigsberger_ratio < 0:
            raise ValueError("koenigsberger_ratio must be zero or positive; for a remanence pointing against the "
                             "field, give it as a vector")
        for name in ("permittivity", "host_permittivity"):       # relative permittivity: 1 is a vacuum
            if getattr(self, name) is not None and getattr(self, name) < 1:
                raise ValueError(f"{name} is relative to a vacuum and must be 1 or more")
        for name in ("conductivity", "host_conductivity"):
            if getattr(self, name) is not None and getattr(self, name) < 0:
                raise ValueError(f"{name} must be zero or positive")
        for name in ("resistivity", "host_resistivity"):
            if getattr(self, name) is not None and getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass
class Survey:
    gravimeter: str = "Scintrex CG-6"
    gravity_field_noise: float = detect.DEFAULT_FIELD_NOISE_UGAL     # µGal
    gravity_instrument_noise: float | None = None                     # µGal, overrides the gravimeter preset
    magnetometer: str = "Overhauser"
    magnetic_field_noise: float = detect.DEFAULT_FIELD_NOISE_NT       # nT
    magnetic_instrument_noise: float | None = None                    # nT, overrides the magnetometer preset
    sensor_height: float = 0.5            # m, magnetometer sensor above ground
    gradiometer: str = "Bartington Grad601"
    gradient_field_noise: float = detect.DEFAULT_FIELD_NOISE_GRADIENT_NT   # nT, of the gradiometer reading
    gradient_instrument_noise: float | None = None                         # nT, overrides the gradiometer preset
    gradiometer_height: float = 0.2       # m, lower sensor above ground (Bartington: about 20 cm in normal use)
    gradiometer_baseline: float | None = None   # m between the sensors; default: the gradiometer preset's
    # What the two sensors read: "vertical" (the vertical component: fluxgates) or "total" (the total field: scalar
    # sensors). Default: the gradiometer preset's; "total" for a gradiometer that is not a preset.
    gradiometer_component: str | None = None
    profile_azimuth: float = 0.0          # degrees east of north; 2D targets strike at right angles to it
    # m between parallel survey lines (they run along profile_azimuth). Given, a compact target is assessed where the
    # survey reads least between two lines instead of on a line through it. Gravity, magnetic and gradient only.
    line_spacing: float | None = None
    latitude: float | None = None         # for the main field (IGRF-14); needed for magnetics
    longitude: float | None = None
    date: str | None = None               # ISO date of the survey; default: today
    gpr_frequency: float | None = None    # MHz, antenna centre frequency; default: from the target depth
    gpr_system_performance: float = gpr.DEFAULT_SYSTEM_PERFORMANCE_DB   # dB, largest two-way loss the system records
    ert_array: str = ert.DEFAULT_ARRAY    # dipole-dipole, wenner, schlumberger or gradient
    ert_electrodes: int = ert.DEFAULT_ELECTRODES
    ert_spacing: float | None = None      # m between electrodes; default: spread about six times the target depth
    ert_noise: float = ert.DEFAULT_NOISE_PERCENT   # % of each apparent resistivity
    ert_invert: bool = True               # also invert noisy synthetic data to see whether the target is recovered
    field_total: float | None = None      # nT; main field given directly instead of IGRF (all three together)
    field_inclination: float | None = None
    field_declination: float | None = None

    def validate(self) -> None:
        """Reject settings no survey can have, before they give a number that only looks like an answer."""
        for name in ("gravity_field_noise", "gravity_instrument_noise", "magnetic_field_noise",
                     "magnetic_instrument_noise", "gradient_field_noise", "gradient_instrument_noise"):
            if getattr(self, name) is not None and getattr(self, name) < 0:
                raise ValueError(f"{name} must be zero or positive")
        for name in ("sensor_height", "gradiometer_height"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} is the height above ground and must be zero or positive")
        if self.gradiometer_component is not None and self.gradiometer_component not in magnetics.COMPONENTS:
            raise ValueError(f"gradiometer_component must be one of {magnetics.COMPONENTS}; "
                             f"got {self.gradiometer_component!r}")
        if self.line_spacing is not None and self.line_spacing <= 0:
            raise ValueError("line_spacing is the distance between survey lines and must be positive")
        if self.latitude is not None and not -90 <= self.latitude <= 90:
            raise ValueError("latitude must be within [-90, 90]")
        if self.longitude is not None and not -180 <= self.longitude <= 360:
            raise ValueError("longitude must be within [-180, 360]")
        if self.field_total is not None and self.field_total <= 0:
            raise ValueError("field_total must be positive")
        if self.field_inclination is not None and not -90 <= self.field_inclination <= 90:
            raise ValueError("field_inclination must be within [-90, 90]")
        if self.field_declination is not None and not -180 <= self.field_declination <= 360:
            raise ValueError("field_declination must be within [-180, 360]")
        if self.date is not None:
            try:
                _dt.date.fromisoformat(self.date)
            except ValueError:
                raise ValueError(f"date must be an ISO date, YYYY-MM-DD; got {self.date!r}") from None


@dataclass
class MethodResult:
    method: str
    available: bool
    reason: str = ""
    contrast: float | None = None
    contrast_units: str = ""
    instrument: str = ""
    instrument_noise: float | None = None
    field_noise: float | None = None
    main_field: dict | None = None
    x: list[float] = field(default_factory=list)
    anomaly: list[float] = field(default_factory=list)
    assessment: detect.Assessment | None = None
    details: dict | None = None           # method-specific figures (GPR: frequency, velocity, attenuation, ...)


@dataclass
class Report:
    version: str
    target: dict
    survey: dict
    methods: list[str]
    results: list[MethodResult]
    recommended: str | None

    def result(self, method: str) -> MethodResult:
        return next(r for r in self.results if r.method == method)

    def to_dict(self, profile: bool = True) -> dict:
        d = asdict(self)
        if not profile:
            for r in d["results"]:
                r.pop("x"), r.pop("anomaly")
        return d

    def summary(self) -> str:
        lines = [f"Detectability {self.version}: {self.target['shape']} in {self.target['host']}"]
        for r in self.results:
            if not r.available:
                lines.append(f"- {r.method}: not assessed ({r.reason})")
                continue
            a = r.assessment
            if r.method == "gpr":
                d = r.details
                margin = 20 * np.log10(a.snr) if a.snr > 0 else float("-inf")
                lines.append(f"- gpr ({d['frequency_mhz']:g} MHz): echo {margin:+.1f} dB against the detection limit, "
                             f"S/N {a.snr:.3g}: {a.verdict}")
            else:
                label = r.method
                if r.method == "gradient" and r.details:
                    reads = "vertical component" if r.details["component"] == "vertical" else "total field"
                    label = f"gradient ({reads}, {r.details['baseline']:g} m baseline)"
                lines.append(f"- {label}: peak {a.peak:.3g} {a.units}, noise {a.noise:.3g} {a.units}, "
                             f"S/N {a.snr:.3g}: {a.verdict}")
            if a.line_spacing is not None:
                lines.append(f"  worst case between lines {a.line_spacing:g} m apart: {100 * a.peak / a.peak_best_line:.0f} % "
                             f"of the best line ({a.peak_best_line:.3g} {a.units}); an ideal survey, see the assumptions")
            if a.verdict != "not detectable":
                lines.append(f"  stations every {a.station_spacing:g} m or less, profile at least "
                             f"{a.profile_length:.0f} m long")
        lines.append(f"Recommended method: {self.recommended}" if self.recommended
                     else "No method is expected to detect this target with these assumptions.")
        return "\n".join(lines)

    def script(self) -> str:
        """A standalone Python script that recomputes this report."""
        target = {k: v for k, v in self.target.items() if v is not None}
        if target.get("shape") != "dyke":
            target.pop("dip", None)
        survey = {k: v for k, v in self.survey.items() if v is not None}
        for prefix, method in (("gpr_", "gpr"), ("ert_", "ert")):   # settings of methods not asked for add nothing
            if method not in self.methods:
                survey = {k: v for k, v in survey.items() if not k.startswith(prefix)}
        # An antenna chosen from the depth is still a choice the script has to carry: every other setting is written
        # out, and leaving this one implicit would let the script answer differently if the rule ever changed.
        if "gpr" in self.methods and survey.get("gpr_frequency") is None:
            chosen = (self.result("gpr").details or {}).get("frequency_mhz")
            if chosen:
                survey["gpr_frequency"] = chosen

        def literal(d):  # JSON text, but Python booleans
            return re.sub(r"(?<=: )(true|false)(?=,?\n)", lambda m: m.group(1).capitalize(),
                          json.dumps(d, indent=4, ensure_ascii=False))
        return SCRIPT.format(
            version=self.version,
            target=literal(target),
            survey=literal(survey),
            methods=json.dumps(self.methods),
        )


SCRIPT = '''"""Reproduces a Detectability result (detectability {version}).

Install: pip install "detectability=={version}"
"""
import detectability
from detectability import evaluate

target = {target}

survey = {survey}

report = evaluate(target, survey, methods={methods})
print(report.summary())
if detectability.__version__ != "{version}":
    print("Note: computed with detectability", detectability.__version__, "- the original used {version}")

# Optional plot (needs matplotlib)
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
if plt:
    shown = [r for r in report.results if r.available]
    fig, axes = plt.subplots(len(shown), 1, figsize=(8, 3 * len(shown)), squeeze=False)
    for ax, r in zip(axes[:, 0], shown):
        ax.plot(r.x, r.anomaly, color="black")
        ax.axhspan(-r.assessment.noise, r.assessment.noise, color="grey", alpha=0.2, label="noise")
        ax.set(xlabel="distance along profile (m)", ylabel=f"{{r.method}} ({{r.assessment.units}})")
        ax.legend()
    plt.tight_layout()
    plt.show()
'''


def _check_types(obj) -> None:
    """Every field holds the kind of value it is declared with: a wrong type is named here, by field, instead of
    surfacing later as a comparison or arithmetic error from somewhere inside a model."""
    for f in fields(obj):
        v, declared = getattr(obj, f.name), str(f.type)
        if v is None:
            if "None" in declared:
                continue
            raise ValueError(f"{f.name} must be given")
        if declared.startswith("str"):
            if not isinstance(v, str):
                raise ValueError(f"{f.name} must be text, got {v!r}")
        elif declared.startswith("bool"):
            if not isinstance(v, bool):
                raise ValueError(f"{f.name} must be true or false, got {v!r}")
        elif isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise ValueError(f"{f.name} must be a number, got {v!r}")
        elif not math.isfinite(v):
            raise ValueError(f"{f.name} must be a finite number")


def _as(cls, value):
    what = cls.__name__.lower()
    if value is None:
        return cls() if cls is Survey else None
    if isinstance(value, cls):
        obj = replace(value)
    else:
        if not isinstance(value, dict):
            raise ValueError(f"{what} must be a dictionary of fields or a {cls.__name__}, got {type(value).__name__}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(str(k) for k in value if k not in known)
        if unknown:
            raise ValueError(f"unknown {what} field(s): {', '.join(unknown)}")
        try:
            obj = cls(**value)
        except TypeError:       # a field without a default was left out
            needed = [f.name for f in fields(cls) if f.name not in value and "None" not in str(f.type)
                      and f.default is MISSING and f.default_factory is MISSING]
            raise ValueError(f"{what} needs {' and '.join(needed) or 'more fields'}") from None
    _check_types(obj)
    return obj


def _profile(t: Target) -> np.ndarray:
    size = t.size or 0.0
    if t.shape == "contact":
        ref = t.depth_bottom
    elif t.shape in ("sphere", "horizontal_cylinder"):
        ref = t.depth_top + size / 2
    else:
        ref = (t.depth_top + t.depth_bottom) / 2
    half = max(8.0 * ref, 5.0 * size, 20.0)
    return np.linspace(-half, half, 1201)


def _contrast(t: Target, method: str):
    try:
        if method == "gravity":
            value = t.density_contrast if t.density_contrast is not None else rocks.contrast(t.material, t.host)
            return value, "kg/m^3", ""
        value = t.susceptibility_contrast if t.susceptibility_contrast is not None else \
            rocks.susceptibility_contrast(t.material, t.host)
        return value, "SI", ""
    except KeyError as e:
        return None, "", str(e.args[0]) + " (give the contrast directly)"


def _gravity(t: Target, x, drho, offset: float = 0.0):
    """``offset``: metres from the target to the survey line, across it. Compact shapes only; 2D ones ignore it."""
    r = (t.size or 0) / 2
    y = np.full_like(x, offset)
    if t.shape == "sphere":
        return gravity.sphere(x, t.depth_top + r, r, drho, y)
    if t.shape == "horizontal_cylinder":
        return gravity.horizontal_cylinder(x, t.depth_top + r, r, drho)
    if t.shape == "vertical_cylinder":
        return gravity.vertical_cylinder(x, t.depth_top, t.depth_bottom, r, drho, y)
    if t.shape == "prism":
        a, c = t.size / 2, (t.length or t.size) / 2
        return gravity.prism(x, y, -a, a, -c, c, t.depth_top, t.depth_bottom, drho)
    if t.shape == "dyke":
        return gravity.dyke(x, t.depth_top, t.depth_bottom, t.size, drho, dip=t.dip)
    return gravity.vertical_step(x, t.depth_top, t.depth_bottom, drho)


def _remanence(t: Target, chi: float, amb) -> tuple[float, float, float] | None:
    """The target's remanent magnetisation as (A/m, inclination, declination), or None when none was given.

    Given as a Koenigsberger ratio Q, it is Q times the magnetisation that the susceptibility contrast induces, along
    the present field (so it carries the sign of the contrast and the total is (1 + Q) times the induced one).
    """
    if t.remanence is not None:
        return (t.remanence, t.remanence_inclination, t.remanence_declination)
    if t.koenigsberger_ratio is not None:
        induced = chi * amb.total / magnetics.T_TO_NT / magnetics.MU0
        return (t.koenigsberger_ratio * induced, amb.inclination, amb.declination)
    return None


def _magnetisation_note(t: Target) -> str:
    """What the magnetisation in a result is made of, for its assumptions."""
    if t.remanence is not None:
        return (f"induced magnetisation plus the remanent magnetisation given ({t.remanence:g} A/m, inclination "
                f"{t.remanence_inclination:g}°, declination {t.remanence_declination:g}°); remanence of the host is "
                "not modelled")
    if t.koenigsberger_ratio is not None:
        q = t.koenigsberger_ratio
        return (f"induced magnetisation plus remanence from the Koenigsberger ratio given (Q = {q:g}, total "
                f"{1 + q:g} times the induced). Q is applied to the magnetisation induced by the susceptibility "
                "contrast: that is the textbook ratio where the host's magnetisation is negligible (steel in soil), "
                "not in a magnetic host rock. The remanence is taken along the present field, which is the "
                "optimistic case: pointing otherwise it gives less, and against the field it partly cancels the "
                "induced part (give it as a vector for another direction). Remanence of the host is not modelled")
    return "induced magnetisation only (no remanence given)"


def _magnetic(t: Target, x, chi, amb, s: Survey, offset: float = 0.0, component: str = "total"):
    r = (t.size or 0) / 2
    kw = dict(azimuth=s.profile_azimuth, height=s.sensor_height, remanence=_remanence(t, chi, amb),
              component=component)
    if t.shape == "sphere":
        return magnetics.sphere(x, t.depth_top + r, r, chi, amb, offset=offset, **kw)
    if t.shape == "horizontal_cylinder":
        return magnetics.horizontal_cylinder(x, t.depth_top + r, r, chi, amb, **kw)
    if t.shape == "vertical_cylinder":
        return magnetics.vertical_cylinder(x, t.depth_top, t.depth_bottom, r, chi, amb, offset=offset, **kw)
    if t.shape == "prism":
        a, c = t.size / 2, (t.length or t.size) / 2
        return magnetics.prism(x, -a, a, -c, c, t.depth_top, t.depth_bottom, chi, amb, offset=offset, **kw)
    if t.shape == "dyke":
        return magnetics.dyke(x, t.depth_top, t.depth_bottom, t.size, chi, amb, dip=t.dip, **kw)
    return magnetics.contact(x, t.depth_top, t.depth_bottom, chi, amb, **kw)


def _main_field(s: Survey):
    given = (s.field_total, s.field_inclination, s.field_declination)
    if all(v is not None for v in given):
        return magnetics.Ambient(*given), {"source": "given", "total": given[0], "inclination": given[1],
                                           "declination": given[2]}
    if s.latitude is None or s.longitude is None:
        return None, None
    f = igrf.field(s.latitude, s.longitude, _dt.date.fromisoformat(s.date))
    return magnetics.Ambient.from_igrf(f), {"source": f.model, "total": round(f.total, 1),
                                           "inclination": round(f.inclination, 3), "declination": round(f.declination, 3)}


def _gradient(t: Target, x, chi, amb, s: Survey, baseline: float, offset: float = 0.0, component: str = "total"):
    """Gradiometer reading: the anomaly at the lower sensor minus that at the upper sensor, in nT. ``component`` is
    what each sensor reads: the total-field anomaly (``"total"``) or the vertical component (``"vertical"``)."""
    low, high = replace(s, sensor_height=s.gradiometer_height), replace(s, sensor_height=s.gradiometer_height + baseline)
    return _magnetic(t, x, chi, amb, low, offset, component) - _magnetic(t, x, chi, amb, high, offset, component)


LINE_METHODS = ("gravity", "magnetic", "gradient")     # methods a line spacing is applied to
#: Said in every result that uses a line spacing. The comparison behind it is tests/test_line_spacing.py.
LINE_SPACING_CAVEAT = (
    "This is the worst case for an ideal survey: straight, evenly spaced lines flown at constant height over flat "
    "ground. A real survey can lose more signal. In the only published line-spacing test we found (Wang et al., 2026, "
    "doi:10.1021/acs.est.6c02007), a drone magnetic survey over a single buried well casing on a steep hillside with "
    "the sensor about 35 m above ground, the share of the signal recovered was lower than this calculation predicts "
    "at every spacing, and the gap widened at spacings above 30 m.")
_POSITIONS = 200      # target positions tried between two lines (even: the midpoint is one of them)
_SCAN = 401           # stations along a line while scanning; the line finally assessed uses the full profile


def _reference_depth(t: Target) -> float:
    size = t.size or 0.0
    return t.depth_top + size / 2 if t.shape in ("sphere", "horizontal_cylinder") else (t.depth_top + t.depth_bottom) / 2


def _nearest(t: Target, height: float) -> float:
    """Distance from the sensor to the nearest part of the target that sets the anomaly's width: its centre for a
    sphere, its top otherwise. Never zero."""
    depth = t.depth_top + (t.size or 0.0) / 2 if t.shape == "sphere" else t.depth_top
    return max(depth + height, 1e-3)


def _line_profile(t: Target, x, height: float, spacing: float, n: int | None = None) -> np.ndarray:
    """Stations along a line beside the target. As long as the usual profile, or longer where the sensor height or
    the line spacing puts the line far from the target; and graded, close together in the middle (about a
    twenty-fifth of the distance to the target) and wider apart towards the ends, so that a narrow anomaly whose peak
    is not at x = 0 is still sampled where it peaks."""
    n = n or len(x)
    half = max(float(x[-1]), 8.0 * (_reference_depth(t) + height), 4.0 * spacing)
    ratio = half / (_nearest(t, height) / 25.0 * (n // 2))       # sinh(k) / k for the grading k
    if ratio <= 1.0:
        return np.linspace(-half, half, n)
    lo, hi = 1e-6, 50.0
    for _ in range(80):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if np.sinh(k) / k < ratio else (lo, k)
    return half * np.sinh(k * np.linspace(-1.0, 1.0, n)) / np.sinh(k)


def _between_lines(model, scan, spacing: float, nearest: float, extent: float):
    """The line a survey with parallel lines ``spacing`` apart reads most on, for a target placed where that reading
    is least.

    ``model(x, offset)`` is the anomaly along a line ``offset`` metres to the side of the target. A line's reading is
    its largest absolute value. For a target at across-line position p (0 <= p < spacing) the lines lie at
    k * spacing - p, and the survey's reading is that of the line that reads most: a target between two lines is found
    if either of them sees it. The worst case is the position p where this is least. It is searched for, not taken as
    the midpoint: a magnetic anomaly is displaced from its source and lopsided, because the field is inclined.

    ``nearest`` is the distance from the sensor to the target and ``extent`` its half-width across the lines; the
    anomaly's peak is looked for within three times the first plus the second to either side of the target. Returns
    (offset of the line to assess, offset of the best line any survey could fly).
    """
    span = spacing + 3.0 * nearest + extent
    count = int(np.clip(2 * span / (nearest / 8.0), 160, 800)) // 2 * 2 + 1       # odd: zero offset is one of them
    offsets = np.linspace(-span, span, count)
    readings = np.array([float(np.abs(model(scan, o)).max()) for o in offsets])
    i = int(readings.argmax())
    best = float(offsets[i])
    if 0 < i < count - 1:       # the top of the parabola through the three readings round the largest
        a, b, c = readings[i - 1], readings[i], readings[i + 1]
        if a - 2 * b + c < 0:
            best += 0.5 * (a - c) / (a - 2 * b + c) * float(offsets[1] - offsets[0])
    worst, worst_offset = np.inf, 0.0
    reach = np.ceil(span / spacing)
    lines = np.arange(-reach, reach + 1) * spacing
    for p in spacing * np.arange(_POSITIONS) / _POSITIONS:
        at = lines - p
        at = at[np.abs(at) <= span]
        seen = np.interp(at, offsets, readings)
        if seen.max() < worst:
            worst, worst_offset = float(seen.max()), float(at[int(seen.argmax())])
    return worst_offset, best


def _gpr_medium(name: str, permittivity, conductivity):
    """Medium from given properties or the GPR table; None for a metal (perfect conductor)."""
    if permittivity is not None:
        return gpr.Medium(permittivity, (conductivity or 0.0) / 1000.0)
    if name in gpr.METALS:
        return None
    m = gpr.medium(name)
    return m if conductivity is None else gpr.Medium(m.permittivity, conductivity / 1000.0)


def _gpr(t: Target, s: Survey, x) -> MethodResult:
    """Ground-penetrating radar: echo of the target's top surface against the system's detection limit."""
    if t.shape == "contact":
        return MethodResult("gpr", False, "a vertical contact has no horizontal surface to reflect the radar wave; "
                            "GPR sees it only as a diffraction at its top edge, which is not modelled")
    if t.depth_top <= 0:
        return MethodResult("gpr", False, "GPR needs the target below the surface (depth_top > 0)")
    try:
        if t.host in gpr.METALS:
            raise KeyError(f"the host cannot be a metal for GPR")
        host = _gpr_medium(t.host, t.host_permittivity, t.host_conductivity)
        target = _gpr_medium(t.material, t.permittivity, t.conductivity)
    except KeyError as e:
        return MethodResult("gpr", False, str(e.args[0]) + " (give permittivity and conductivity directly)")
    if s.gpr_system_performance <= 0 or (s.gpr_frequency is not None and s.gpr_frequency <= 0):
        raise ValueError("gpr_frequency and gpr_system_performance must be positive")

    f_mhz = s.gpr_frequency or gpr.frequency_for_depth(t.depth_top)
    f = f_mhz * 1e6
    R = gpr.reflection(host, target, f)
    lam = host.wavelength(f)
    v = host.velocity(f)
    a = (t.size or 0) / 2
    if t.shape in ("sphere", "horizontal_cylinder"):
        centre = t.depth_top + a
        r = np.hypot(x, centre) - a
        factor = gpr.size_factor("sphere" if t.shape == "sphere" else "cylinder", r, lam, a=a)
    else:
        r = np.hypot(x, t.depth_top)
        if t.shape == "vertical_cylinder":
            factor = gpr.size_factor("disc", r, lam, a=a)
        elif t.shape == "prism":
            factor = gpr.size_factor("rectangle", r, lam, width=t.size, length=t.length or t.size)
        else:
            factor = gpr.size_factor("strip", r, lam, width=t.size)
    amplitude = gpr.echo(r, host, R, factor, f)
    floor = 10 ** (-s.gpr_system_performance / 20)
    snr_profile = amplitude / floor
    a_ = detect.assess(x, snr_profile, 1.0, depth=t.depth_top, method="gpr")
    nyquist = lam / 4
    a_.station_spacing = detect._nice(min(a_.width / detect.STATIONS_ACROSS, nyquist))
    t0 = gpr.two_way_time_ns(t.depth_top, v)
    window = 1.3 * gpr.two_way_time_ns(max(t.depth_top + (t.size or 0), t.depth_top), v)
    alpha = float(host.attenuation_db(f))
    alpha_low, alpha_high = float(host.attenuation_db(25e6)), float(host.attenuation_db(1e9))
    k_a = 2 * np.pi * a / lam
    a_.assumptions = [
        f"Signal-to-noise thresholds: >= {detect.CLEAR:g} clearly detectable, {detect.MARGINAL:g}-{detect.CLEAR:g} "
        f"marginal, < {detect.MARGINAL:g} not detectable; S/N is the echo over the system's detection limit.",
        f"System performance {s.gpr_system_performance:g} dB (largest two-way loss recorded, referred to 1 m; "
        "typical systems 90-130 dB). It includes antenna gain and coupling; clutter and noise at the site lower it.",
        f"Antenna {f_mhz:g} MHz" + ("" if s.gpr_frequency else " (chosen from the target depth)") +
        f"; host: relative permittivity {host.permittivity:g}, conductivity {host.conductivity * 1000:g} mS/m, "
        f"velocity {v / 1e9:.3g} m/ns, attenuation {alpha:.3g} dB/m (one way).",
        "Reflection coefficient " + ("-1 (metal)" if target is None else f"{abs(R):.3g} (normal incidence, "
                                     f"target permittivity {target.permittivity:g}, conductivity "
                                     f"{target.conductivity * 1000:g} mS/m)") + ".",
        "The ground's properties do not change with frequency in this model: permittivity and conductivity are "
        "constants, so no relaxation or scattering loss is included anywhere in the band, not only above 500 MHz. "
        "What remains is conduction loss from the exact wavenumber, which does grow with frequency where the ground "
        f"is lossy: in this host {alpha_low:.3g} dB/m at 25 MHz and {alpha_high:.3g} dB/m at 1 GHz. Apart from that, "
        "the antenna changes the modelled depth limit only through the target-size factor: hardly at all for a target "
        "large against the wavelength, and in favour of the higher frequency for a small one. That is the opposite of "
        "real ground, which loses more at high frequency: the model gives a high frequency its gain on a small target "
        "without its cost in the ground, so that is where its figures are most optimistic.",
        "Homogeneous host with frequency-independent properties; real soils lose more at high frequency, so wet or "
        "clayey ground above ~500 MHz is optimistic.",
        f"Trace spacing at most a quarter wavelength in the host ({nyquist:.3g} m) and {detect.STATIONS_ACROSS} traces "
        "across the echo.",
        f"Two-way time to the target top {t0:.3g} ns; record at least {window:.3g} ns (30 % margin).",
    ]
    if t.shape in ("sphere", "horizontal_cylinder"):
        a_.assumptions.append("Curved target: geometric optics" + (f"; small against the wavelength (k a = {k_a:.2g}), "
                              "Rayleigh scaling applied" if k_a < 1 else "") + ".")
    else:
        a_.assumptions.append("Echo of the flat top surface; a top smaller than the first Fresnel zone returns the "
                              "fraction of the zone it covers.")
    if (t.size or 0) < nyquist:
        a_.assumptions.append(f"The target ({t.size:g} m) is smaller than the vertical resolution (a quarter "
                              f"wavelength, {nyquist:.3g} m): it shows as a diffraction hyperbola, its size is not resolved.")
    if t.shape in TWO_D:
        a_.assumptions.append("2D target: infinitely long along strike, at right angles to the profile.")
    details = {"frequency_mhz": float(f_mhz),
               # Whether the antenna was asked for or worked out from the depth: a reader of the numbers alone,
               # an assistant or another program, should not have to read the prose to find out.
               "frequency_source": "given" if s.gpr_frequency else "auto",
               "velocity_m_per_ns": float(v / 1e9), "attenuation_db_per_m": alpha,
               "attenuation_db_per_m_25mhz": alpha_low, "attenuation_db_per_m_1ghz": alpha_high,
               "wavelength_m": float(lam), "reflection_coefficient": float(abs(R)), "two_way_time_ns": float(t0),
               "time_window_ns": float(window), "vertical_resolution_m": float(nyquist),
               "margin_db": float(20 * np.log10(a_.snr)) if a_.snr > 0 else None,
               "system_performance_db": s.gpr_system_performance}
    return MethodResult("gpr", True, contrast=abs(R), contrast_units="reflection coefficient",
                        instrument=f"{f_mhz:g} MHz antenna", x=x.round(4).tolist(), anomaly=snr_profile.tolist(),
                        assessment=a_, details=details)


_NOT_FOR_ERT = {"density_contrast", "susceptibility_contrast", "remanence", "remanence_inclination",
                "remanence_declination", "koenigsberger_ratio", "permittivity", "conductivity", "host_permittivity",
                "host_conductivity"}


def _ert(t: Target, s: Survey) -> MethodResult:
    """Electrical resistivity tomography: locally with pyGIMLi, else through DETECTABILITY_ERT_URL, else not available."""
    import os
    try:
        if ert.available():
            d = ert.run(t, s)
        elif os.environ.get("DETECTABILITY_ERT_URL"):
            try:
                # Only what ERT uses, and only what was given: the service runs its own copy of the library, and
                # a field that copy does not know yet (a magnetic one, say) would be refused as unknown.
                sent = {k: v for k, v in asdict(t).items() if v is not None and k not in _NOT_FOR_ERT}
                d = ert.remote(sent, asdict(s), os.environ["DETECTABILITY_ERT_URL"])
            except Exception as e:  # the service is down or too slow: say so instead of failing the whole report
                return MethodResult("ert", False, f"the ERT service did not answer ({type(e).__name__}); try again later")
            if not d.get("available", False):
                return MethodResult("ert", False, d.get("reason", "the ERT service could not compute this target"))
        else:
            return MethodResult("ert", False, 'needs pyGIMLi: pip install "detectability[ert]"')
    except KeyError as e:
        return MethodResult("ert", False, str(e.args[0]) + " (give resistivity and host_resistivity directly)")
    a = d.pop("assessment")
    d["assessment"] = detect.Assessment(**a)
    return MethodResult(**d)


def evaluate(target, survey=None, methods=DEFAULT_METHODS) -> Report:
    """Model ``target`` (a ``Target`` or dict) for each method and assess it for ``survey`` (a ``Survey`` or dict)."""
    t, s = _as(Target, target), _as(Survey, survey)
    t.validate()
    s.validate()
    if s.date is None:
        s.date = _dt.date.today().isoformat()
    if isinstance(methods, str) or not all(isinstance(m, str) for m in methods):
        raise ValueError(f"methods must be a list of method names, chosen from {', '.join(METHODS)}")
    methods = list(methods)
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"unknown method(s): {', '.join(sorted(unknown))}; choose from {', '.join(METHODS)}")

    x = _profile(t)
    results = []
    for method in methods:
        if method == "gpr":
            results.append(_gpr(t, s, x))
            continue
        if method == "ert":
            results.append(_ert(t, s))
            continue
        contrast, units, problem = _contrast(t, method)
        if contrast is None:
            results.append(MethodResult(method, False, problem))
            continue
        if method == "gravity":
            inst = s.gravity_instrument_noise if s.gravity_instrument_noise is not None else \
                detect.GRAVIMETERS_UGAL.get(s.gravimeter)
            if inst is None:
                results.append(MethodResult(method, False, f"unknown gravimeter {s.gravimeter!r}"))
                continue
            noise = detect.effective_noise(inst, s.gravity_field_noise)
            model = lambda xs, offset: _gravity(t, xs, contrast, offset) * SI_TO_UGAL      # noqa: E731
            res = MethodResult(method, True, contrast=contrast, contrast_units=units, instrument=s.gravimeter,
                               instrument_noise=inst, field_noise=s.gravity_field_noise)
        else:
            amb, info = _main_field(s)
            if amb is None:
                results.append(MethodResult(method, False, "needs the survey location (latitude, longitude) for the "
                                            "main field, or field_total/inclination/declination"))
                continue
            if method == "magnetic":
                inst = s.magnetic_instrument_noise if s.magnetic_instrument_noise is not None else \
                    detect.MAGNETOMETERS_NT.get(s.magnetometer)
                if inst is None:
                    results.append(MethodResult(method, False, f"unknown magnetometer {s.magnetometer!r}"))
                    continue
                noise = detect.effective_noise(inst, s.magnetic_field_noise)
                model = lambda xs, offset: _magnetic(t, xs, contrast, amb, s, offset)      # noqa: E731
                res = MethodResult(method, True, contrast=contrast, contrast_units=units, instrument=s.magnetometer,
                                   instrument_noise=inst, field_noise=s.magnetic_field_noise, main_field=info)
            else:
                preset = detect.INSTRUMENTS.get(s.gradiometer)
                inst = s.gradient_instrument_noise if s.gradient_instrument_noise is not None else \
                    (preset.noise if preset and preset.method == "gradient" else None)
                baseline = s.gradiometer_baseline if s.gradiometer_baseline is not None else \
                    (preset.baseline if preset and preset.method == "gradient" else None)
                if inst is None or baseline is None:
                    results.append(MethodResult(method, False, f"unknown gradiometer {s.gradiometer!r} (or give "
                                                "gradient_instrument_noise and gradiometer_baseline)"))
                    continue
                if baseline <= 0 or s.gradiometer_height < 0:
                    raise ValueError("gradiometer_baseline must be positive and gradiometer_height zero or positive")
                is_preset = preset is not None and preset.method == "gradient"
                component = s.gradiometer_component or (preset.component if is_preset else "total")
                noise = detect.effective_noise(inst, s.gradient_field_noise)
                model = lambda xs, offset, b=baseline, c=component: _gradient(     # noqa: E731
                    t, xs, contrast, amb, s, b, offset, c)
                res = MethodResult(method, True, contrast=contrast, contrast_units=units, instrument=s.gradiometer,
                                   instrument_noise=inst, field_noise=s.gradient_field_noise, main_field=info,
                                   details={"component": component, "baseline": baseline})
        if noise <= 0:      # signal over nothing is not a signal-to-noise ratio
            raise ValueError(f"the effective {method} noise is zero: give an instrument or field noise above zero")
        between = s.line_spacing is not None and t.shape not in TWO_D
        xs = x
        if between:
            height = {"gravity": 0.0, "magnetic": s.sensor_height, "gradient": s.gradiometer_height}[method]
            xs = _line_profile(t, x, height, s.line_spacing)
            scan = _line_profile(t, x, height, s.line_spacing, _SCAN)
            extent = (t.length or t.size) / 2 if t.shape == "prism" else (t.size or 0.0) / 2
            line_offset, best_offset = _between_lines(model, scan, s.line_spacing, _nearest(t, height), extent)
            anomaly = model(xs, line_offset)
        else:
            anomaly = model(x, 0.0)
        a = detect.assess(xs, anomaly, noise, depth=t.depth_top, method=method)
        if between and a.shape != "none":
            a.line_spacing, a.line_offset = s.line_spacing, line_offset
            a.peak_over_target = float(np.abs(model(xs, 0.0)).max())
            a.peak_best_line = max(float(np.abs(model(xs, best_offset)).max()), a.peak_over_target, a.peak)
            a.assumptions.append(
                f"Line spacing {s.line_spacing:g} m: parallel lines along the profile azimuth ({s.profile_azimuth:g}°). "
                f"The target is placed where the survey reads least, and the profile assessed is the line that reads "
                f"most there, {abs(line_offset):.3g} m to the side of the target: {a.peak:.3g} {a.units}, "
                f"{100 * a.peak / a.peak_best_line:.0f} % of the best line a survey could fly "
                f"({a.peak_best_line:.3g} {a.units}); a line through the target reads {a.peak_over_target:.3g} {a.units}.")
            a.assumptions.append(LINE_SPACING_CAVEAT)
        elif s.line_spacing is not None:
            a.assumptions.append(f"Line spacing {s.line_spacing:g} m has no effect here: a 2D target is infinitely "
                                 "long across the profile, so every line that crosses it reads the same.")
        preset = detect.INSTRUMENTS.get(res.instrument)
        overridden = {"gravity": s.gravity_instrument_noise, "magnetic": s.magnetic_instrument_noise,
                      "gradient": s.gradient_instrument_noise}[method] is not None
        if preset and not overridden:
            a.assumptions.append(f"{res.instrument}: {preset.noise:g} {a.units} per reading ({preset.basis}; "
                                 f"{preset.reference} data sheet).")
        if t.shape in TWO_D:
            a.assumptions.append("2D target: infinitely long along strike, at right angles to the profile.")
        if method == "magnetic":
            a.assumptions.append(f"Sensor {s.sensor_height:g} m above ground; profile azimuth {s.profile_azimuth:g}°; "
                                 f"{_magnetisation_note(t)}, no demagnetisation.")
        if method == "gradient":
            top = s.gradiometer_height + baseline
            if component == "vertical":
                reads = ("Each sensor reads the vertical component of the field, as a fluxgate does"
                         + ("" if s.gradiometer_component else f" ({res.instrument} is a fluxgate gradiometer)")
                         + "; for sensors that read the total field, set gradiometer_component to \"total\".")
            else:
                reads = ("Each sensor reads the total field, as a scalar sensor does (Overhauser, caesium)"
                         + ("" if s.gradiometer_component or is_preset else
                            f"; {res.instrument} is not a preset, so this is assumed")
                         + "; for a fluxgate gradiometer, set gradiometer_component to \"vertical\".")
            a.assumptions.append(f"Reading: lower sensor ({s.gradiometer_height:g} m above ground) minus upper sensor "
                                 f"({top:g} m), in nT over the {baseline:g} m baseline; diurnal variation and the regional "
                                 f"field cancel. {reads} Profile azimuth {s.profile_azimuth:g}°; "
                                 f"{_magnetisation_note(t)}.")
        res.x, res.anomaly, res.assessment = xs.round(4).tolist(), anomaly.tolist(), a
        results.append(res)

    if s.line_spacing is not None:
        for r in results:
            if r.available and r.method not in LINE_METHODS:
                r.assessment.assumptions.append(f"Line spacing ({s.line_spacing:g} m) is not applied to this method: "
                                                "the result is for a profile over the target.")
    ranked = sorted((r for r in results if r.available and r.assessment.verdict != "not detectable"),
                    key=lambda r: r.assessment.snr, reverse=True)
    return Report(__version__, asdict(t), asdict(s), methods, results, ranked[0].method if ranked else None)

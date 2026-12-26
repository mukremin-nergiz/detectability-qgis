"""Magnetic anomaly of simple near-surface targets: the total-field anomaly or its vertical component.

Conventions
-----------
- Right-handed frame: x north, y east, z down; depths positive downwards; metres.
- The ambient (main) field is given by its total intensity (nT), inclination (degrees, positive down) and declination
  (degrees east of north); ``igrf.field`` provides it from location and date.
- ``susceptibility`` is the contrast (target minus host) in SI units. Induced magnetisation is M = chi * F / mu0;
  self-demagnetisation is neglected (valid for chi << 1). Optional remanent magnetisation is given as
  ``(intensity A/m, inclination, declination)``.
- Profiles run along ``azimuth`` (degrees east of north) through the target; ``x`` is the distance along the profile.
  The sensor is ``height`` metres above the ground.
- Results are the total-field anomaly in nT: the projection of the anomalous field on the main-field direction, valid when
  the anomaly is much smaller than the main field. This is what a scalar magnetometer reads (proton, Overhauser,
  caesium).
- With ``component="vertical"`` the result is instead the vertical component of the anomalous field in nT, positive
  downwards. This is what a single-axis fluxgate held upright reads, and so what a fluxgate gradiometer takes the
  difference of (Bartington Grad-01-1000L data sheet DS0060: "a vertical component magnetic gradiometer"). It is an
  exact projection, with no condition on the size of the anomaly. The two readings are the same where the main field is
  vertical and differ elsewhere: the magnetisation is unchanged, only the direction the field is read along.
- 2D targets (horizontal cylinder, dyke, contact) strike perpendicular to the profile and extend to infinity along strike.

References
----------
- Blakely, R. J. (1996). Potential Theory in Gravity and Magnetic Applications, Cambridge University Press, ch. 4, 5, 9.
- Telford, W. M., Geldart, L. P., Sheriff, R. E. (1990). Applied Geophysics, 2nd ed., Cambridge University Press, ch. 3.
- Frischknecht, F. C., Muth, L., Grette, R., Buckley, T., Kornegay, B. (1983). Geophysical methods for locating
  abandoned wells. U.S. Geological Survey Open-File Report 83-702, section IV.B (the pole-pair model of a casing).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Vacuum permeability, H/m (CODATA 2018), the value gpr.py and Harmonica use. It was 4 pi 1e-7 here until 0.7.0, which
# differs by 5.4e-10: induced anomalies do not depend on it (chi F / mu0 times mu0), but a remanent magnetisation given
# in A/m does, and with the old value the comparison with Harmonica stood at 9e-8 % instead of 4e-14 %.
MU0 = 1.25663706212e-6
T_TO_NT = 1e9


@dataclass(frozen=True)
class Ambient:
    """Main field: total intensity (nT), inclination and declination (degrees)."""

    total: float
    inclination: float
    declination: float

    @classmethod
    def from_igrf(cls, main_field) -> "Ambient":
        return cls(main_field.total, main_field.inclination, main_field.declination)


def unit_vector(inclination: float, declination: float) -> np.ndarray:
    """Unit vector (north, east, down) for a direction given by inclination and declination in degrees."""
    i, d = np.radians(inclination), np.radians(declination)
    return np.array([np.cos(i) * np.cos(d), np.cos(i) * np.sin(d), np.sin(i)])


COMPONENTS = ("total", "vertical")


def projection(ambient: Ambient, component: str = "total") -> np.ndarray:
    """Unit vector (north, east, down) the anomalous field is read along: the main-field direction for the total-field
    anomaly (``"total"``), straight down for the vertical component (``"vertical"``)."""
    if component == "total":
        return unit_vector(ambient.inclination, ambient.declination)
    if component == "vertical":
        return np.array([0.0, 0.0, 1.0])
    raise ValueError(f"component must be one of {COMPONENTS}; got {component!r}")


def magnetisation(susceptibility: float, ambient: Ambient, remanence: tuple[float, float, float] | None = None) -> np.ndarray:
    """Magnetisation vector (north, east, down) in A/m: induced plus optional remanent."""
    induced = susceptibility * ambient.total / T_TO_NT / MU0 * unit_vector(ambient.inclination, ambient.declination)
    if remanence is None:
        return induced
    intensity, inc, dec = remanence
    return induced + intensity * unit_vector(inc, dec)


def _profile_points(x, azimuth: float, height: float, offset: float = 0.0):
    """(north, east, down) of the stations: ``x`` along the profile, ``offset`` metres to its right."""
    x = np.asarray(x, float)
    a = np.radians(azimuth)
    return np.stack([x * np.cos(a) - offset * np.sin(a), x * np.sin(a) + offset * np.cos(a),
                     np.full_like(x, -height)], axis=-1)


def sphere(x, depth: float, radius: float, susceptibility: float, ambient: Ambient, azimuth: float = 0.0,
           height: float = 0.0, remanence=None, offset: float = 0.0, component: str = "total"):
    """Buried sphere (dipole): cavity, ore body, buried object. ``depth`` is to the centre.

    ``offset`` moves the profile sideways, for a survey line that does not pass over the body: the distance in metres
    from the body to the line, measured to the right of the profile direction (as in ``pole_pair``). The same holds
    for ``prism`` and ``vertical_cylinder``. ``component`` chooses the reading, in this and in every other model of
    this module: ``"total"`` for the total-field anomaly, ``"vertical"`` for the vertical component (see the module
    notes).
    """
    if depth <= radius:
        raise ValueError("depth to the centre must exceed the radius (the sphere must be buried)")
    m = magnetisation(susceptibility, ambient, remanence) * (4.0 / 3.0 * np.pi * radius**3)
    r = _profile_points(x, azimuth, height, offset) - np.array([0.0, 0.0, depth])
    dist = np.linalg.norm(r, axis=-1, keepdims=True)
    rhat = r / dist
    b = MU0 / (4 * np.pi) * (3.0 * (rhat @ m)[..., None] * rhat - m) / dist**3
    return b @ projection(ambient, component) * T_TO_NT


def _in_plane(vec: np.ndarray, azimuth: float) -> np.ndarray:
    """Components of a (north, east, down) vector along the profile and downwards."""
    a = np.radians(azimuth)
    return np.array([vec[0] * np.cos(a) + vec[1] * np.sin(a), vec[2]])


def horizontal_cylinder(x, depth: float, radius: float, susceptibility: float, ambient: Ambient, azimuth: float = 0.0,
                        height: float = 0.0, remanence=None, component: str = "total"):
    """Infinite horizontal cylinder (tunnel, pipe, gallery) striking perpendicular to the profile; ``depth`` is to the
    axis. A 2D line dipole: B = mu0 / (2 pi r^2) * (2 (m.r) r - m)."""
    if depth <= radius:
        raise ValueError("depth to the axis must exceed the radius")
    m = _in_plane(magnetisation(susceptibility, ambient, remanence), azimuth) * (np.pi * radius**2)
    u = np.asarray(x, float)
    r = np.stack([u, np.full_like(u, -height - depth)], axis=-1)
    dist2 = np.sum(r**2, axis=-1, keepdims=True)
    rhat = r / np.sqrt(dist2)
    b = MU0 / (2 * np.pi) * (2.0 * (rhat @ m)[..., None] * rhat - m) / dist2
    return b @ _in_plane(projection(ambient, component), azimuth) * T_TO_NT


def polygon(x, vertices, susceptibility: float, ambient: Ambient, azimuth: float = 0.0, height: float = 0.0,
            remanence=None, component: str = "total"):
    """2D body of polygonal cross-section (any shape), striking perpendicular to the profile.

    ``vertices`` are (distance along profile, depth) pairs in either order. The uniformly magnetised body is replaced by
    the magnetic surface charge M.n on its sides; each straight side has a closed-form field (Blakely 1996, ch. 9;
    equivalent to Talwani & Heirtzler 1964).
    """
    v = np.asarray(vertices, float)
    if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3:
        raise ValueError("need at least three (x, depth) vertices")
    if v[:, 1].min() + height <= 0:
        raise ValueError("the body must lie below the sensor (raise the sensor or bury the body)")
    area2 = np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1])
    if area2 < 0:                              # make the order counter-clockwise in the (x, depth) plane
        v = v[::-1]
    m = _in_plane(magnetisation(susceptibility, ambient, remanence), azimuth)
    f = _in_plane(projection(ambient, component), azimuth)
    obs = np.stack([np.asarray(x, float), np.full(np.shape(x), -height, float)], axis=-1)
    b = np.zeros(obs.shape)
    for p1, p2 in zip(v, np.roll(v, -1, axis=0)):
        side = p2 - p1
        length = np.hypot(*side)
        if length == 0:
            continue
        t = side / length
        n = np.array([t[1], -t[0]])            # outward normal for a counter-clockwise polygon
        sigma = m @ n                          # magnetic surface charge, A/m
        rel = obs - p1
        a, c = rel @ t, rel @ n                # along-side and normal coordinates of the observation point
        r1 = np.hypot(a, c)
        r2 = np.hypot(a - length, c)
        along = np.log(r1 / r2)
        normal = np.arctan2(c * length, c**2 + a * (a - length))
        b += sigma * (along[..., None] * t + normal[..., None] * n)
    return MU0 / (2 * np.pi) * (b @ f) * T_TO_NT


def dyke(x, top: float, bottom: float, width: float, susceptibility: float, ambient: Ambient, azimuth: float = 0.0,
         dip: float = 90.0, centre: float = 0.0, height: float = 0.0, remanence=None, component: str = "total"):
    """2D dyke (or buried wall, filled trench, vein) of horizontal ``width``, from ``top`` to ``bottom`` depth.
    ``dip`` in degrees from horizontal, towards +x for dips below 90."""
    if not (0 <= top < bottom and width > 0 and 0 < dip <= 180):
        raise ValueError("need 0 <= top < bottom, width > 0 and 0 < dip <= 180")
    shift = (bottom - top) / np.tan(np.radians(dip)) if dip != 90 else 0.0
    w = width / 2.0
    verts = [(centre - w, top), (centre + w, top), (centre + w + shift, bottom), (centre - w + shift, bottom)]
    return polygon(x, verts, susceptibility, ambient, azimuth, height, remanence, component)


def _to_profile_frame(vec: np.ndarray, azimuth: float) -> np.ndarray:
    """(north, east, down) -> (along profile, across profile, down); right-handed like the input frame."""
    a = np.radians(azimuth)
    return np.array([vec[0] * np.cos(a) + vec[1] * np.sin(a), -vec[0] * np.sin(a) + vec[1] * np.cos(a), vec[2]])


def prism(x, along1: float, along2: float, across1: float, across2: float, top: float, bottom: float,
          susceptibility: float, ambient: Ambient, azimuth: float = 0.0, height: float = 0.0, remanence=None,
          offset: float = 0.0, component: str = "total"):
    """Right rectangular prism (room, foundation, buried block, tank) with sides parallel and perpendicular to the
    profile: [along1, along2] along it, [across1, across2] across it, from ``top`` to ``bottom`` depth.

    From the gravity gradient tensor by Poisson's relation, B = mu0 / (4 pi) * T M with T per unit G * drho
    (Blakely 1996, §5.2; equivalent to Bhattacharyya 1964).
    """
    from .gravity import prism_tensor

    if top + height <= 0:
        raise ValueError("the body must lie below the sensor (raise the sensor or bury the body)")
    m = _to_profile_frame(magnetisation(susceptibility, ambient, remanence), azimuth)
    f = _to_profile_frame(projection(ambient, component), azimuth)
    x = np.asarray(x, float)
    t = prism_tensor(x, np.full_like(x, offset), along1, along2, across1, across2, top + height, bottom + height)
    return MU0 / (4 * np.pi) * np.einsum("i,...ij,j->...", f, t, m) * T_TO_NT


def vertical_cylinder(x, top: float, bottom: float, radius: float, susceptibility: float, ambient: Ambient,
                      azimuth: float = 0.0, height: float = 0.0, remanence=None, offset: float = 0.0,
                      component: str = "total"):
    """Vertical cylinder (shaft, well, sinkhole pipe) from ``top`` to ``bottom`` depth, axis on the profile at x = 0
    (or ``offset`` metres to the left of it).

    Exact: from the cylinder's gravity gradient tensor (``gravity.vertical_cylinder_tensor``) by Poisson's relation,
    B = mu0 / (4 pi) * T M, as for the prism.
    """
    from .gravity import vertical_cylinder_tensor

    if top + height <= 0:
        raise ValueError("the body must lie below the sensor (raise the sensor or bury the body)")
    m = _to_profile_frame(magnetisation(susceptibility, ambient, remanence), azimuth)
    f = _to_profile_frame(projection(ambient, component), azimuth)
    x = np.asarray(x, float)
    t = vertical_cylinder_tensor(x, np.full_like(x, offset), radius, top + height, bottom + height)
    return MU0 / (4 * np.pi) * np.einsum("i,...ij,j->...", f, t, m) * T_TO_NT


def pole_pair(x, strength: float, top: float, separation: float, ambient: Ambient, azimuth: float = 0.0,
              height: float = 0.0, offset: float = 0.0, component: str = "total"):
    """Vertical steel casing as a pair of magnetic poles: one at ``top`` metres below ground, the other
    ``separation`` metres beneath it. ``strength`` is the pole strength in A m.

    This is the model a casing is fitted with when it has been measured, rather than computed from a susceptibility:
    a steel pipe is magnetised along its axis, by the Earth's field and by whatever remanence it carries, and at any
    distance large against its diameter that is the field of two poles of opposite sign at its ends. Each pole gives
    B = mu0 / (4 pi) * p * r / r^3 (Frischknecht and others, 1983, eq. 1), so the anomaly of a long casing falls as
    the inverse square of the distance to its top, and that of a short one faster.

    A positive ``strength`` is a casing magnetised downwards, the direction the Earth's field gives it in the
    northern hemisphere, with a positive anomaly above it. The total-field anomaly ignores the main field's intensity,
    so ``ambient`` supplies only the direction of projection (and nothing at all for ``component="vertical"``).
    ``offset`` moves the profile sideways: it is the distance in metres from the casing to the profile line, measured
    to the right of the profile direction, for a survey line that does not pass over the well. Several pole pairs (a
    second string of casing) are added by calling this once for each.
    """
    if separation <= 0:
        raise ValueError("separation between the poles must be positive")
    if top + height <= 0:
        raise ValueError("the casing must lie below the sensor (raise the sensor or bury the casing)")
    x = np.asarray(x, float)
    a = np.radians(azimuth)
    north = x * np.cos(a) - offset * np.sin(a)
    east = x * np.sin(a) + offset * np.cos(a)
    f = projection(ambient, component)

    def pole(p: float, depth: float):
        down = -(height + depth)                      # from the pole up to the sensor, in a frame with z down
        r3 = (north**2 + east**2 + down**2) ** 1.5
        return MU0 / (4 * np.pi) * p * (f[0] * north + f[1] * east + f[2] * down) / r3

    # Magnetised downwards: the upper end is the negative pole, the lower end the positive one.
    return (pole(-strength, top) + pole(strength, top + separation)) * T_TO_NT


def contact(x, top: float, bottom: float, susceptibility: float, ambient: Ambient, azimuth: float = 0.0,
            edge: float = 0.0, height: float = 0.0, remanence=None, far: float = 1e9, component: str = "total"):
    """2D vertical contact: a slab from ``top`` to ``bottom`` depth for x > ``edge`` (fault, edge of a fill or of a
    magnetic unit). The slab is closed ``far`` metres away, where its effect is negligible."""
    if not 0 <= top < bottom:
        raise ValueError("need 0 <= top < bottom")
    verts = [(edge, top), (edge + far, top), (edge + far, bottom), (edge, bottom)]
    return polygon(x, verts, susceptibility, ambient, azimuth, height, remanence, component)

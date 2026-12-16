# [Cut locus of an ellipsoid of revolution](@id ellipsoid)

## Introduction

On a curved surface, a geodesic leaving a point ``q_0`` is the shortest path to its nearby points, but
it stops being so if it is followed for too long. The point where this happens is the *cut
point* of the geodesic, and the set of all these points is the *cut locus* of ``q_0``. A geodesic can be
cut for two reasons. Either another geodesic of the same length reaches the same point, or the
geodesic meets the envelope of its neighbours; the points of this envelope are the *conjugate points*,
and they form the *conjugate locus*.

We compute both loci on an oblate ellipsoid of revolution, the sphere flattened by a factor
``\varepsilon < 1`` along its axis,
```math
x = \cos\varphi\cos\theta, \quad y = \cos\varphi\sin\theta, \quad z = \varepsilon\sin\varphi,
```
where ``\theta`` is the longitude and ``\varphi`` the latitude. The metric induced by the Euclidean metric
of ``\mathbf{R}^3`` is ``g_1(\varphi)\,\mathrm{d}\theta^2 + g_2(\varphi)\,\mathrm{d}\varphi^2`` with
```math
g_1(\varphi) = \cos^2\varphi, \quad g_2(\varphi) = \sin^2\varphi + \varepsilon^2\cos^2\varphi.
```
Itoh and Kiyohara [^1] proved that the cut locus of a general point of an ellipsoid is a segment of a
curvature line. Here ``q_0 = (0, 0)`` lies on the equator, and the cut locus is an arc of the equator, centred
at the antipodal point.

This page is a port to [OptimalControl.jl](https://control-toolbox.org/OptimalControl.jl) of the notebook
[the ellipsoid of revolution](https://ct.gitlabpages.inria.fr/gallery/geometry2D/ellipsoid/ellipsoid.html)
by Olivier Cots (2022), from the former [ct gallery](https://ct.gitlabpages.inria.fr/gallery/); see also the
work of Bonnard, Cots and Jassionnesse [^2] on conjugate and cut loci on surfaces.

```@example main
using OptimalControl
using NLPModelsIpopt
using OrdinaryDiffEq
using ForwardDiff
using LinearAlgebra
using Plots
using Printf
nothing # hide
```

## Shortest paths as an optimal control problem

The control is the velocity. Minimising the energy in time ``1`` gives the shortest paths, followed at
constant speed, and the length of the path is ``\sqrt{2E}`` if ``E`` is the minimal energy.

```@example main
const ε = 0.75
const q0 = [0.0, 0.0]
g1(φ) = cos(φ)^2
g2(φ) = sin(φ)^2 + ε^2 * cos(φ)^2

function shortest(θf, φf)
    ocp = @def begin
        t ∈ [0, 1], time
        q = (θ, φ) ∈ R², state
        u ∈ R², control
        q(0) == q0
        q(1) == [θf, φf]
        ∂(θ)(t) == u₁(t)
        ∂(φ)(t) == u₂(t)
        0.5∫(g1(φ(t)) * u₁(t)^2 + g2(φ(t)) * u₂(t)^2) → min
    end
    return ocp
end
nothing # hide
```

We go to a point of the equator, at longitude ``2.6``. The direct method is started once from a path
through the north and once from a path through the south.

```@example main
θc = 2.6
ocp = shortest(θc, 0.0)
paths = map((1, -1)) do s
    init = @init ocp begin
        q(t) := [θc * t, s * 0.5 * sin(π * t)]
    end
    solve(ocp; init=init, grid_size=200, scheme=:gauss_legendre_2, display=false)
end
for (s, name) in zip(paths, ("north", "south"))
    @printf("%s: length %.10f  %s\n", name, sqrt(2objective(s)), successful(s))
end
```

The two paths have the same length, and this length is smaller than ``2.6``, the length of the arc of
equator, which is also a geodesic. This point is thus reached by two shortest paths: it belongs to the cut
locus. We now compute the whole locus, with the extremals of the problem.

## The exponential map

The pseudo-Hamiltonian is maximised by ``u_1 = p_\theta/g_1(\varphi)`` and ``u_2 = p_\varphi/g_2(\varphi)``. With
this feedback, the problem gives the flow of the extremals. We restrict to ``H = 1/2``, so that the
geodesics are parameterised by their length, and the initial costate is defined by the angle ``\alpha``
between the geodesic and the equator. The *exponential map* ``\exp(t, \alpha)`` is the point reached at
time ``t``.

```@example main
feedback(q, p) = [p[1] / g1(q[2]), p[2] / g2(q[2])]
z = Flow(ocp, feedback; abstol=1e-12, reltol=1e-12, dtmax=0.05)

p_of(α) = [cos(α) * sqrt(g1(q0[2])), sin(α) * sqrt(g2(q0[2]))]
expmap(t, α) = z(0.0, q0, p_of(α), t)[1]
nothing # hide
```

!!! note
    Along the equator the state is exact whatever the step, so the integrator would take steps that
    are too large for the derivatives of the flow that we need below. The option `dtmax` prevents it.

## Following a path of zeros

Both loci are curves of zeros of a map ``F(y, \lambda)`` depending on a parameter ``\lambda``. We follow such a
curve with a predictor along the tangent and a corrector given by Newton's method. The derivatives of
``F``, hence of the flow, are computed by automatic differentiation.

```@example main
function follow(F, y, λs)
    ys = typeof(y)[]
    for (i, λ) in enumerate(λs)
        if i > 1
            μ = λs[i - 1]
            J = ForwardDiff.jacobian(v -> F(v, μ), y)
            y -= J \ ForwardDiff.derivative(l -> F(y, l), μ) * (λ - μ)
        end
        for _ in 1:8
            δ = ForwardDiff.jacobian(v -> F(v, λ), y) \ F(y, λ)
            y -= δ
            norm(δ) < 1e-11 && break
        end
        norm(F(y, λ)) < 1e-8 || error("no convergence at λ = $λ")
        push!(ys, y)
    end
    return ys
end
nothing # hide
```

## Conjugate locus

The point ``\exp(t, \alpha)`` is conjugate to ``q_0`` when the exponential map is singular there, that is when
```math
F_{\mathrm{conj}}(t, \alpha) = \det \exp'(t, \alpha) = 0.
```
We follow the first zero in ``t`` when ``\alpha`` goes from ``-\pi/2`` to ``\pi/2``; the other half of the locus is
its image by the symmetry ``\theta \mapsto -\theta``.

```@example main
Fconj(t, α) = det(ForwardDiff.jacobian(y -> expmap(y[1], y[2]), [t, α]))
conjugate(t, αs) = first.(follow((y, α) -> [Fconj(y[1], α)], [t], αs))

gap = 1e-2
αs = range(-π / 2 + gap, π / 2 - gap; length=121)
tc = conjugate(float(π), αs)
conj_locus = expmap.(tc, αs)

t_eq = conjugate(2.36, [0.0])[1]
@printf("conjugate time at α = -π/2 + 0.01: %.8f (notebook: 3.35156853)\n", tc[1])
@printf("conjugate time along the equator:  %.8f (exact value πε: %.8f)\n", t_eq, π * ε)
```

The value along the equator is known exactly, since the curvature of the surface is constant there,
equal to ``1/\varepsilon^2``, so that the first conjugate time is ``\pi\varepsilon``.

## Cut locus

A point ``q`` is reached at the same time ``t`` by the geodesics of angles ``\alpha_1`` and ``\alpha_2`` when
```math
F_{\mathrm{split}}(t, \alpha_1, q, \alpha_2) = (q - \exp(t, \alpha_1),\ q - \exp(t, \alpha_2)) = 0.
```
With ``\alpha_2`` as a parameter, there are four equations for the four unknowns ``(t, \alpha_1, q)``. The first
point is found on the equator, for ``\alpha_2 = 0.8``; the curve is then followed in both directions, towards
the equator and towards the meridian. Note that the symmetry ``\varphi \mapsto -\varphi`` is not used:
``\alpha_1 = -\alpha_2`` is a result of the computation.

```@example main
Fsplit(y, α2) = [y[3:4] - expmap(y[1], y[2]); y[3:4] - expmap(y[1], α2)]

α_in = range(0.8, 1e-3; length=40)
α_out = range(0.8, π / 2 - 1e-3; length=40)
t_start = follow((y, α) -> [expmap(y[1], α)[2]], [2.6], [0.8])[1][1]      # φ = 0 again
inner = follow(Fsplit, [t_start; -0.8; expmap(t_start, 0.8)], α_in)
outer = follow(Fsplit, inner[1], α_out)

cut = [reverse(inner); outer[2:end]]
α_cut = [reverse(α_in); α_out[2:end]]
@printf("largest |φ| on the cut locus: %.1e\n", maximum(abs(y[4]) for y in cut))
@printf("largest |α₁ + α₂|:            %.1e\n", maximum(abs(y[2] + α) for (y, α) in zip(cut, α_cut)))
@printf("first longitude:              %.7f (πε = %.7f)\n", cut[1][3], π * ε)
@printf("last longitude:               %.4f (π = %.4f)\n", cut[end][3], π)
```

The cut locus is thus the arc of the equator of longitudes between ``\pi\varepsilon`` and
``2\pi - \pi\varepsilon``. Its two ends are conjugate points, where the conjugate locus has a cusp; the other
points are reached by two shortest paths. As expected, every geodesic is cut before its first
conjugate point.

```@example main
tc_cut = map((y, α) -> conjugate(y[1] + 0.2, [α])[1], cut, α_cut)
@printf("smallest difference between conjugate and cut times: %.1e\n", minimum(tc_cut - first.(cut)))

# the first point of the page again: cut time of the geodesics that meet at longitude θc
y = cut[argmin(abs(y[3] - θc) for y in cut)]
G(v, θ) = expmap(v[1], v[2]) - [θ, 0.0]
tθ = follow(G, [y[1], -y[2]], [y[3], θc])[2][1]
@printf("length at longitude %.1f: %.10f (direct method: %.10f)\n", θc, tθ, sqrt(2objective(paths[1])))
```

## Geodesics, wavefront and loci

The *wavefront* at time ``t`` is the set of the points reached by all geodesics at this time. Its
self-intersections are points of the cut locus, as long as the geodesics that meet there are still
minimising.

```@example main
# geodesics up to their cut time; by symmetry the angle can be taken in (0, π/2)
function cut_time(α)
    β = abs(rem(α, π, RoundNearest))
    i = argmin(abs.(α_cut .- β))
    return follow(Fsplit, cut[i], [α_cut[i], β])[2][1]
end
angles = (0.5:23.5) .* (2π / 24)
geodesics = [[expmap(t, α) for t in range(1e-6, cut_time(α); length=80)] for α in angles]
half = range(-π / 2 + 1e-3, π / 2 - 1e-3; length=300)
front = [expmap(2.7, α) for α in half]
equator = [y[3:4] for y in cut]

mirror(c) = [[-q[1], q[2]] for q in c]
curves = [[(c, :steelblue, 0.8, "") for c in geodesics];
    [(c, :green, 1.5, l) for (c, l) in ((front, "wavefront, t = 2.7"), (mirror(front), ""))];
    [(c, :red, 2, l) for (c, l) in ((conj_locus, "conjugate locus"), (mirror(conj_locus), ""))];
    [(c, :black, 3, l) for (c, l) in ((equator, "cut locus"), (mirror(equator), ""))]]

plt = plot(; xlabel="θ", ylabel="φ", size=(800, 450), legend=:top, xlims=(-π, π), ylims=(-1.6, 1.6))
for (c, color, lw, label) in curves
    plot!(plt, first.(c), last.(c); color, lw, label)
end
scatter!(plt, [0], [0]; color=:black, label="q₀")
```

*Geodesics from ``q_0`` in the plane ``(\theta, \varphi)``, each stopped at its cut point, with the conjugate locus, the
cut locus and the wavefront at time ``2.7``. The wavefront crosses itself on the cut locus.*

The same picture on the ellipsoid is seen from a point above the antipodal side, where
the loci are.

```@example main
const az, el = π - 0.45, 0.45                                    # direction of the viewer
const viewer = [cos(el) * cos(az), cos(el) * sin(az), sin(el)]
point(q) = [cos(q[2]) * cos(q[1]), cos(q[2]) * sin(q[1]), ε * sin(q[2])]
screen(X) = (-sin(az) * X[1] + cos(az) * X[2],
    -sin(el) * cos(az) * X[1] - sin(el) * sin(az) * X[2] + cos(el) * X[3])
visible(X) = dot([X[1], X[2], X[3] / ε^2], viewer) ≥ 0             # the outward normal faces the viewer

plt = plot(; aspect_ratio=:equal, axis=false, grid=false, size=(650, 520), legend=:outerbottom)
function draw!(plt, c, color, lw, label; hidden=0.15)
    X = point.(c)
    P = screen.(X)
    front_part = [visible(x) ? p : (NaN, NaN) for (x, p) in zip(X, P)]
    hidden > 0 && plot!(plt, P; color, lw=lw / 2, alpha=hidden, label="")
    plot!(plt, front_part; color, lw, label)
end
for θ in range(0, 2π; length=25)[2:end]
    draw!(plt, [[θ, φ] for φ in range(-π / 2, π / 2; length=80)], :gray80, 0.5, ""; hidden=0)
end
for φ in range(-π / 2, π / 2; length=13)
    draw!(plt, [[θ, φ] for θ in range(0, 2π; length=160)], :gray80, 0.5, ""; hidden=0)
end
for (c, color, lw, label) in curves
    draw!(plt, c, color, lw, label)
end
# outline of the ellipsoid on the screen: an ellipse of half axes 1 and b
b = sqrt(sin(el)^2 + ε^2 * cos(el)^2)
plot!(plt, [(cos(s), b * sin(s)) for s in range(0, 2π; length=200)]; color=:black, lw=1, label="")
```

*The same curves on the ellipsoid; the parts on the hidden side are faint. The conjugate locus is an
astroid-like curve with four cusps, two of which are the ends of the cut locus.*

## Reproducibility

```@setup main
using Pkg
using InteractiveUtils
```

```@example main
using Markdown # hide
Markdown.parse(join([ # hide
    "| Download | Contents |", # hide
    "| :--- | :--- |", # hide
    "| [`Project.toml`](assets/Project.toml) | the packages this documentation depends on directly |", # hide
    "| [`Manifest.toml`](assets/Manifest.toml) | the exact version of every package in the resolved dependency tree |", # hide
], "\n")) # hide
```

::: details Environment used to build this documentation

**Julia version and operating system**

```@example main
versioninfo() # hide
```

**Direct dependencies**

```@example main
Pkg.status() # hide
```

**Full dependency tree**

```@example main
Pkg.status(; mode = PKGMODE_MANIFEST) # hide
```

:::

## References

[^1]: Itoh, J.; Kiyohara, K. The cut loci and the conjugate loci on ellipsoids. *Manuscripta Math.* **114** (2004), no. 2, 247-264. [doi:10.1007/s00229-004-0455-z](https://doi.org/10.1007/s00229-004-0455-z).

[^2]: Bonnard, B.; Cots, O.; Jassionnesse, L. Geometric and numerical techniques to compute conjugate and cut loci on Riemannian surfaces. In *Geometric Control Theory and Sub-Riemannian Geometry*, Springer INdAM Series **5** (2014), 53-72. [doi:10.1007/978-3-319-02132-4_4](https://doi.org/10.1007/978-3-319-02132-4_4).

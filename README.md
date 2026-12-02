# Watch the video that explains our project

[Click the link!](https://youtu.be/d5wLESjSqSo)

# Airfoil PINN: physics, losses, and architecture

This note explains the physics used for the plunging-airfoil model, how its losses relate to the fixed-cylinder model, and what the three network variants contain. The attached [paper](docs/rahul_etal.pdf) is the reference for the moving-boundary setup. The implementation details below describe the trainers in `generalized_PINN/` and `airfoil_PINN/`.

## Physical setup

The airfoil data describe a two-dimensional, incompressible flow around a thin elliptic body. The model uses a fixed laboratory (Eulerian) frame: the coordinates `(x,y)` stay fixed while the airfoil moves through them. In the supplied case the ellipse has semi-axes `a=0.5`, `b=0.0625`, and translates vertically without rotating. Its center follows

$$
y_c(t)=y_0+A\sin(\omega t+\phi),\qquad
\dot y_c(t)=A\omega\cos(\omega t+\phi).
$$

The supplied motion is `A=0.25`, `ω=4`, and `φ≈0`. The paper writes the same harmonic motion with a cosine; that is an equivalent choice of phase.

The supplied airfoil case has `Re=300`; the fixed-cylinder comparison case has `Re=100`.

For a Newtonian incompressible fluid, the nondimensional Navier–Stokes equations in the fluid are

$$
u_t+u u_x+v u_y = -p_x+Re^{-1}(u_{xx}+u_{yy})
$$
and
$$
v_t+u v_x+v v_y = -p_y+Re^{-1}(v_{xx}+v_{yy}),
$$
and
$$
u_x+v_y = 0.
$$

Here `u` and `v` are the two velocity components, `p` is pressure, and `Re` is Reynolds number. Pressure is absent from the airfoil velocity files, and the requested network output is only `(u,v)`. Therefore the current trainer does **not** output pressure or apply the two momentum residuals with a learned pressure field. Instead, it takes the curl of the momentum equations to eliminate pressure.

Define the two-dimensional vorticity as

$$
\omega_z=v_x-u_y.
$$

The pressure-free fluid residuals used in the trainer are

$$
r_c=u_x+v_y,\qquad
r_\omega=(\omega_z)_t+u(\omega_z)_x+v(\omega_z)_y
-Re^{-1}\big((\omega_z)_{xx}+(\omega_z)_{yy}\big).
$$

The vorticity equation is the curl of incompressible Navier–Stokes, so it carries momentum information without a pressure output. It requires third derivatives of the velocity network with respect to space and time, which makes this physics term more expensive to evaluate. It also does not recover pressure.

## Loss terms

The total loss currently used by `generalized_PINN/train.py` is

$$
\mathcal L=\mathcal L_{data}
+\lambda_{wall}\mathcal L_{wall}
+\lambda_{physics}(\mathcal L_c+\mathcal L_\omega).
$$

The default config sets `λ_wall=1` and `λ_physics=1`; both can be tuned in the JSON config.

- **Velocity data loss, `L_data`:** mean squared error between predicted and measured `u,v` at the selected fixed spatial sensors and their recorded times. The trainer uses 64 sensor locations by default. Measurements inside the airfoil at a given time are skipped.
- **Fluid physics loss, `L_c + L_ω`:** mean squared continuity and vorticity-transport residuals at collocation points in the fluid. Points inside the ellipse are rejected.
- **Wall loss, `L_wall`:** mean squared difference between predicted velocity and the prescribed no-slip wall velocity at points sampled on the body surface.

The moving-wall condition is

$$
\mathbf u(x\in\Gamma_b,t)=\mathbf V_b(t)=(0,\dot y_c(t)).
$$

Because the body only translates, every point on its surface has the same wall velocity at a given time. For the stationary cylinder the target is `(0,0)`; for the plunging airfoil it is `(0, ẏ_c(t))`.

### Other terms in the paper

The paper’s broader MB-PINN loss also describes a separate inlet-velocity loss. That term is useful when the true inlet boundary and its velocity are known. This trainer does not currently add a separate inlet loss; its supervised velocity term uses sensor measurements, and the default domains are cropped near-body regions. An artificial crop edge should not automatically be treated as a physical inlet.

The immersed-boundary solver in the paper has a momentum forcing term and a continuity source inside or near the solid. The PINN here does not learn those IBM terms. It excludes the solid from the fluid residuals and imposes wall velocity on the analytic ellipse boundary instead.

The paper also includes a backward-compatible loss for one sequential-learning variant. The current `segmented` experiment transfers weights from one time segment to the next, but does not add an explicit backward-compatibility or segment-interface loss. The `attention` architecture is a separate model choice, not a loss term.

The paper also discusses preferential sampling based on flow features. The current trainer instead uses deterministic farthest-point sensor locations, samples data times from the available records, and samples fluid collocation points uniformly in the crop bounds while rejecting points inside the body.

## One architecture, case-specific physics

The cylinder and airfoil can use the same network because the network input has the same feature layout for both cases. It receives normalized `(x,y,t)` plus Reynolds number, body axes, current body position and velocity, and an approximate signed distance to the body. The cylinder has equal axes, zero motion amplitude, and zero wall speed. The airfoil has unequal axes and nonzero vertical position and wall speed.

The measured-velocity loss and fluid-equation residuals have the same form for both cases. The body condition supplies case-specific targets: zero velocity for the fixed cylinder and the prescribed moving-wall velocity for the airfoil. Thus the moving-wall part is inactive for the cylinder while the airfoil uses it. The same weights and architecture can be trained jointly with balanced batches from both datasets.

**Current-code detail:** the shared trainer has one global `boundary_weight`, so its generic wall loss is applied to both cases with the appropriate target. It does not currently set the entire cylinder wall loss to zero independently. If “leave out the extra loss” means removing all cylinder wall supervision while retaining the airfoil wall loss, that requires a per-case boundary weight. The motion-specific wall velocity itself is already zero for the cylinder.

The present geometry implementation supports circles and ellipses, including the supplied cylinder and elliptic airfoil. Other shapes need a corresponding body-distance, masking, and boundary-sampling rule. The two supplied cases also change shape, motion, and Reynolds number together; comparing them does not by itself isolate the effect of any one change.

## Model architecture

The feature builder maps the physical query and case metadata into 11 inputs:

1. normalized `x`, `y`, and `t`;
2. scaled `log10(Re)`;
3. the two body semi-axes relative to the domain scale;
4. normalized current body-center coordinates;
5. current body velocity components;
6. approximate signed distance to the body.

All variants return exactly two values, `u` and `v`.

### Plain model

For width `w`, the plain backbone is a fully connected tanh network:

```text
11 input features → Linear(11, w) → tanh
                  → Linear(w, w)  → tanh
                  → Linear(w, w)  → tanh
                  → Linear(w, 2)  → (u, v)
```

### Attention model

For a query at time `t`, the attention variant builds three feature tokens at `t−0.1ΔT`, `t`, and `t+0.1ΔT`, clipping times at the dataset window. A shared linear embedding maps each token to width `w`. Learned query, key, and value projections let the center-time token attend over those three tokens. The attended vector then passes through the same two-hidden-layer tanh head and the two-value output layer.

### Segmented model

The segmented variant uses the plain backbone. It divides the normalized time range into equal intervals, trains sequentially, and initializes each interval from the weights learned on the previous interval. The final weights from each interval are kept so inference routes a query to its corresponding segment. With the supplied configuration this is four segments. It changes the training schedule and temporal coverage, not the layer layout.

The `plain`, `attention`, and `segmented` variants can be run through `generalized_PINN/train.py`; `airfoil_PINN/train.py` is an airfoil-only entry point to the same implementation.

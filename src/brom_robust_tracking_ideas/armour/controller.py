from typing import Mapping, Tuple, Union

import numpy as np
from pydrake.multibody.plant import MultibodyPlant
from pydrake.multibody.tree import ModelInstanceIndex, PrismaticJoint, RevoluteJoint
from pydrake.systems.framework import BasicVector, Context, LeafSystem

# A relative uncertainty for every link, or one for each link (by body name)
RelativeUncertainty = Union[float, Mapping[str, float]]

# Basis of the symmetric 3x3 matrices, in the order (xx, yy, zz, xy, xz, yz)
_INERTIA_ENTRIES = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
_INERTIA_BASIS = np.zeros((6, 3, 3))
for _k, (_row, _col) in enumerate(_INERTIA_ENTRIES):
    _INERTIA_BASIS[_k, _row, _col] = _INERTIA_BASIS[_k, _col, _row] = 1.0


class RobustTrackingArmController(LeafSystem):
    """
    *Description*

    The robust, passivity-based tracking controller from Section VII of

        J. Michaux et al., "Can't Touch This: Real-Time, Safe Motion Planning and
        Control for Manipulators Under Uncertainty" (ARMOUR), arXiv:2301.13308.

    It tracks a desired joint trajectory with a bounded error, even though the masses
    and inertias of the arm's links are only known to within some relative uncertainty.
    It can fill brom_drake's ``kJointTrajectoryTracker`` role. ::

                                       ---------------------------------
        arm_joint_position ----------> |                               |
        arm_joint_velocity ----------> |                               |
        desired_joint_positions -----> |  RobustTrackingArmController  | ----> applied_arm_torque
        desired_joint_velocities ----> |                               |
        desired_joint_accelerations -> |                               |
                                       ---------------------------------

    With e = q_d - q, the controller tracks the modified reference velocity
    v_a = q_d' + K_r e, whose tracking error is r = e' + K_r e. The applied torque is ::

        u = tau + gamma * r / ||r||

        tau   = M(q) v_a' + C(q, q') v_a + g(q)        (using the nominal model)
        gamma = max(0, (|r|^T w_M - alpha * h) / ||r||)
        h     = V_M - sup(0.5 r^T M(q) r)              (over all models in the uncertainty set)

    where w_M bounds (elementwise) the difference between tau and the same expression
    evaluated with any model in the uncertainty set. (The paper writes u = tau - v,
    with v = -gamma * r / ||r||.)

    The paper computes w_M and sup(...) with an interval version of the Recursive
    Newton-Euler Algorithm. Both expressions are linear in each link's mass and
    inertia, so this class evaluates their worst cases directly instead.

    *Notes*

    - The guarantee of ``calc_tracking_error_bounds()`` assumes that the arm starts close
      to the trajectory (0.5 r^T M r <= V_M), that the true model is in the uncertainty set,
      that torques are not saturated and that the controller runs (nearly) continuously.
      This controller does not enforce torque limits.
    - "Nearly continuously" matters for arms with very light links. The gain of the robust input
      can reach ||w_M||^2 / (4 alpha V_M), so as a rule of thumb (not from the paper), the
      controller's time step should be below 8 alpha V_M sigma_m / ||w_M||^2, where sigma_m is the
      smallest eigenvalue of the mass matrix. For example, the Kinova Gen3 URDF has no rotor
      inertias (sigma_m is about 2e-4), so it needs a time step of about 1e-4 s for 3% uncertainty. Adding
      realistic rotor inertias to the plant relaxes this. To check, verify that 0.5 r^T M r <= V_M.
    - The center of mass of each link is assumed to be known exactly.
    - Links attached to the arm (e.g., a welded gripper) are part of the model. Any joints
      they have are treated as fixed at the plant's default positions.
    - Joint damping and reflected rotor inertia are compensated, and assumed to be exact.

    *Parameters*

    plant: pydrake.multibody.plant.MultibodyPlant
        The finalized plant with the nominal model of the arm.

    arm_model: pydrake.multibody.tree.ModelInstanceIndex
        The arm. Every joint must be an actuated revolute or prismatic joint.

    K_r: float or np.ndarray, optional
        The (positive) feedback gain, or one gain for each joint. Default is 5, as in the paper.

    V_M: float, optional
        The (positive) level of the Lyapunov function 0.5 r^T M r that the robust input
        maintains. Smaller values lead to smaller tracking errors. Default is 1e-2, as in the paper.

    alpha: float, optional
        The slope of the linear class-K function alpha(h) = alpha * h. Default is 1, as in the paper.

    mass_uncertainty: float or Mapping[str, float], optional
        The relative uncertainty of the links' masses (e.g., 0.03 is +/- 3%). Use a mapping from
        body names to values to choose it for each link; missing links have no uncertainty.
        Default is 0.03, as in the paper.

    inertia_uncertainty: float or Mapping[str, float], optional
        The relative uncertainty of each entry of the links' rotational inertias (about their
        centers of mass). Default is None, which uses the same value as ``mass_uncertainty``.

    *Usage*

    .. code-block:: python

        from brom_drake.productions.roles.all import kJointTrajectoryTracker
        from brom_robust_tracking_ideas.armour import RobustTrackingArmController

        controller = RobustTrackingArmController(plant, arm_model, mass_uncertainty=0.03)
        kJointTrajectoryTracker.connect_performer_ports_to(builder, controller)
    """

    def __init__(
        self,
        plant: MultibodyPlant,
        arm_model: ModelInstanceIndex,
        K_r: Union[float, np.ndarray] = 5.0,
        V_M: float = 1e-2,
        alpha: float = 1.0,
        mass_uncertainty: RelativeUncertainty = 0.03,
        inertia_uncertainty: RelativeUncertainty = None,
    ):
        LeafSystem.__init__(self)
        self.set_name("RobustTrackingArmController")

        self.plant, self.arm = plant, arm_model
        self.plant_context = plant.CreateDefaultContext()
        self._collect_joints()
        self._collect_links()

        # Gains
        n = len(self.joints)
        self.K_r = np.broadcast_to(np.asarray(K_r, dtype=float), (n,)).copy()
        self.V_M, self.alpha = float(V_M), float(alpha)
        if not (np.all(self.K_r > 0) and self.V_M > 0 and self.alpha > 0):
            raise ValueError(
                f"K_r, V_M and alpha must be positive; received {K_r}, {V_M} and {alpha}."
            )

        # Uncertainty of each inertial parameter: 1 mass + 6 inertia entries per link
        if inertia_uncertainty is None:
            inertia_uncertainty = mass_uncertainty
        self.relative_uncertainty = np.column_stack(
            [self._uncertainty_of_each_link(mass_uncertainty, "mass_uncertainty")]
            + [
                self._uncertainty_of_each_link(
                    inertia_uncertainty, "inertia_uncertainty"
                )
            ]
            * 6
        )

        # Ports
        self.arm_joint_position_port = self.DeclareVectorInputPort(
            "arm_joint_position", n
        )
        self.arm_joint_velocity_port = self.DeclareVectorInputPort(
            "arm_joint_velocity", n
        )
        self.desired_joint_positions_port = self.DeclareVectorInputPort(
            "desired_joint_positions", n
        )
        self.desired_joint_velocities_port = self.DeclareVectorInputPort(
            "desired_joint_velocities", n
        )
        self.desired_joint_accelerations_port = self.DeclareVectorInputPort(
            "desired_joint_accelerations", n
        )
        self.DeclareVectorOutputPort("applied_arm_torque", n, self.CalcArmTorques)

    def _collect_joints(self):
        """
        *Description*

        Collects the arm's joints (in the order of the arm's velocities) and the
        constants that describe them.
        """
        plant = self.plant
        joints = [plant.get_joint(idx) for idx in plant.GetJointIndices(self.arm)]
        joints = [joint for joint in joints if joint.num_velocities() > 0]
        self.joints = sorted(joints, key=lambda joint: joint.velocity_start())

        for joint in self.joints:
            if not isinstance(joint, (RevoluteJoint, PrismaticJoint)):
                raise ValueError(
                    f'Joint "{joint.name()}" is a {joint.type_name()} joint, but only'
                    + " revolute and prismatic joints are supported."
                )

        # Find the joint that each actuator drives
        actuators = [
            plant.get_joint_actuator(idx)
            for idx in plant.GetJointActuatorIndices(self.arm)
        ]
        joint_names = [joint.name() for joint in self.joints]
        actuated_names = [actuator.joint().name() for actuator in actuators]
        if len(joint_names) == 0 or sorted(joint_names) != sorted(actuated_names):
            raise ValueError(
                "Every joint of the arm must have exactly one actuator."
                + f"\nJoints: {joint_names}\nActuated joints: {actuated_names}"
                + "\n(DrakeReadyURDFConverter can add actuators to a URDF without them.)"
            )
        self.joint_of_actuator = [joint_names.index(name) for name in actuated_names]

        # Constants
        self.is_revolute = np.array([isinstance(j, RevoluteJoint) for j in self.joints])
        self.joint_axes = np.array(
            [
                j.revolute_axis() if revolute else j.translation_axis()
                for j, revolute in zip(self.joints, self.is_revolute)
            ]
        )
        # Joints without limits can wrap around, so their errors must as well
        self.is_continuous = np.array(
            [
                revolute
                and np.isinf(j.position_lower_limit())
                and np.isinf(j.position_upper_limit())
                for j, revolute in zip(self.joints, self.is_revolute)
            ]
        )
        self.damping = np.array([j.default_damping() for j in self.joints])
        self.reflected_inertia = np.zeros(len(self.joints))
        for actuator, i in zip(actuators, self.joint_of_actuator):
            self.reflected_inertia[i] = actuator.default_reflected_inertia()

    def _collect_links(self):
        """
        *Description*

        Collects all bodies (with mass) that are moved by the arm's joints, and
        their nominal inertial parameters.
        """
        plant = self.plant
        moved_by = [
            set(plant.GetBodiesKinematicallyAffectedBy([joint.index()]))
            for joint in self.joints
        ]
        indices = sorted(set().union(*moved_by), key=int)
        self.links = [
            plant.get_body(idx)
            for idx in indices
            if plant.get_body(idx).default_mass() > 0
        ]

        # moves_link[b, i] is 1 if joint i moves link b. Similarly for
        # moves_joint[j, i] and the child body of joint j.
        self.moves_link = np.array(
            [[body.index() in moved for moved in moved_by] for body in self.links],
            dtype=float,
        ).reshape(len(self.links), len(self.joints))
        self.moves_joint = np.array(
            [
                [joint.child_body().index() in moved for moved in moved_by]
                for joint in self.joints
            ],
            dtype=float,
        )

        self.link_coms, self.link_gravity, parameters = [], [], []
        for body in self.links:
            M_B = body.default_spatial_inertia()
            mass, com = M_B.get_mass(), M_B.get_com()
            I_com = M_B.CalcRotationalInertia().CopyToFullMatrix3() - mass * (
                com @ com * np.eye(3) - np.outer(com, com)
            )
            self.link_coms.append(com)
            parameters.append([mass] + [I_com[entry] for entry in _INERTIA_ENTRIES])
            self.link_gravity.append(
                plant.gravity_field().gravity_vector()
                * plant.is_gravity_enabled(body.model_instance())
            )
        # Each row contains (mass, Ixx, Iyy, Izz, Ixy, Ixz, Iyz) of a link. The
        # inertia is about the center of mass and expressed in the body's frame.
        self.link_parameters = np.array(parameters).reshape(-1, 7)
        self.link_gravity = np.array(self.link_gravity).reshape(-1, 3)

    def _uncertainty_of_each_link(
        self, uncertainty: RelativeUncertainty, argument_name: str
    ) -> np.ndarray:
        names = [body.name() for body in self.links]
        if isinstance(uncertainty, Mapping):
            unknown_names = set(uncertainty) - set(names)
            if unknown_names:
                raise ValueError(
                    f"{argument_name} contains unknown links {sorted(unknown_names)}."
                    + f"\nThe arm moves these links: {names}"
                )
            values = np.array([uncertainty.get(name, 0.0) for name in names])
        else:
            values = np.full(len(names), float(uncertainty))

        if not np.all((values >= 0) & (values < 1)):
            raise ValueError(
                f"{argument_name} must be in the interval [0, 1); received {uncertainty}."
            )
        return values

    def _calc_parameter_torques(
        self,
        q: np.ndarray,
        v: np.ndarray,
        v_a: np.ndarray,
        vdot_a: np.ndarray,
        with_gravity: bool = True,
    ) -> np.ndarray:
        """
        *Description*

        Computes the contribution of each inertial parameter of each link to ::

            M(q) vdot_a + C(q, v) v_a + g(q)

        where M' - 2C is skew-symmetric (i.e., this is the "passivity-based" version
        of the Newton-Euler equations, which uses both v and v_a). Summing over all
        parameters gives the torques of the nominal model.

        *Returns*

        torques: np.ndarray of shape (n_links, 7, n_joints)
        """
        plant, context = self.plant, self.plant_context
        plant.SetPositions(context, self.arm, q)

        # Pose of each joint and link, expressed in the world frame
        X_WJ = [
            joint.frame_on_child().CalcPoseInWorld(context) for joint in self.joints
        ]
        z = np.array([X.rotation() @ a for X, a in zip(X_WJ, self.joint_axes)])
        p_WJ = np.array([X.translation() for X in X_WJ])
        X_WB = [plant.EvalBodyPoseInWorld(context, body) for body in self.links]
        R_WB = np.array([X.rotation().matrix() for X in X_WB]).reshape(-1, 3, 3)
        p_WC = np.array([X @ com for X, com in zip(X_WB, self.link_coms)]).reshape(
            -1, 3
        )

        # Jacobians have the shape (n_points, n_joints, 3)
        revolute = self.is_revolute[None, :, None]

        def translational_jacobian(points, moves):
            arms = points[:, None, :] - p_WJ[None, :, :]
            return moves[:, :, None] * np.where(revolute, np.cross(z[None], arms), z)

        Jw_joint = self.moves_joint[:, :, None] * revolute * z
        Jw = self.moves_link[:, :, None] * revolute * z
        Jv = translational_jacobian(p_WC, self.moves_link)

        # Velocities, and the time derivatives of the Jacobians
        w_joint = np.einsum("jic,i->jc", Jw_joint, v)
        v_joint = np.einsum(
            "jic,i->jc", translational_jacobian(p_WJ, self.moves_joint), v
        )
        w, v_com = np.einsum("bic,i->bc", Jw, v), np.einsum("bic,i->bc", Jv, v)
        zdot = np.cross(w_joint, z)
        Jw_dot = self.moves_link[:, :, None] * revolute * zdot
        Jv_dot = self.moves_link[:, :, None] * np.where(
            revolute,
            np.cross(zdot[None], p_WC[:, None, :] - p_WJ[None, :, :])
            + np.cross(z[None], v_com[:, None, :] - v_joint[None, :, :]),
            zdot,
        )

        # Reference velocities and accelerations
        w_a = np.einsum("bic,i->bc", Jw, v_a)
        wdot_a = np.einsum("bic,i->bc", Jw, vdot_a) + np.einsum(
            "bic,i->bc", Jw_dot, v_a
        )
        a_a = np.einsum("bic,i->bc", Jv, vdot_a) + np.einsum("bic,i->bc", Jv_dot, v_a)
        if with_gravity:
            a_a = a_a - self.link_gravity

        # Newton: force per unit of mass
        mass_torques = np.einsum("bic,bc->bi", Jv, a_a)

        # Euler (in the body frame, where the inertia is constant):
        # moment per unit of each inertia entry, I w_a' + w_a x (I w)
        w_B = np.einsum("bwc,bw->bc", R_WB, w)
        w_a_B = np.einsum("bwc,bw->bc", R_WB, w_a)
        wdot_a_B = np.einsum("bwc,bw->bc", R_WB, wdot_a - np.cross(w, w_a))
        moments = np.einsum("krc,bc->bkr", _INERTIA_BASIS, wdot_a_B) + np.cross(
            w_a_B[:, None, :], np.einsum("krc,bc->bkr", _INERTIA_BASIS, w_B)
        )
        inertia_torques = np.einsum("bic,bcr,bkr->bki", Jw, R_WB, moments)

        torques = np.concatenate([mass_torques[:, None, :], inertia_torques], axis=1)
        return self.link_parameters[:, :, None] * torques

    def calc_nominal_torque_and_disturbance_bound(
        self, q: np.ndarray, v: np.ndarray, v_a: np.ndarray, vdot_a: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        *Description*

        Computes the nominal input, tau, and the largest (elementwise) difference
        between it and the torques of any model in the uncertainty set, w_M.

        *Returns*

        tau: np.ndarray
            The nominal, passivity-based input for each joint.

        w_M: np.ndarray
            The (nonnegative) bound on the disturbance of each joint.
        """
        torques = self._calc_parameter_torques(q, v, v_a, vdot_a)
        tau = torques.sum(axis=(0, 1))
        tau = tau + self.reflected_inertia * vdot_a + self.damping * v
        w_M = np.einsum("bk,bki->i", self.relative_uncertainty, np.abs(torques))
        return tau, w_M

    def calc_largest_lyapunov_value(self, q: np.ndarray, r: np.ndarray) -> float:
        """
        *Description*

        Computes the largest value of V = 0.5 r^T M(q) r over the uncertainty set.
        """
        zero = np.zeros_like(r)
        M_r = self._calc_parameter_torques(q, zero, zero, r, with_gravity=False)
        V = 0.5 * M_r @ r
        return (
            V.sum()
            + np.sum(self.relative_uncertainty * np.abs(V))
            + 0.5 * r @ (self.reflected_inertia * r)
        )

    def calc_joint_torques(
        self,
        q: np.ndarray,
        v: np.ndarray,
        q_d: np.ndarray,
        v_d: np.ndarray,
        vdot_d: np.ndarray,
    ) -> np.ndarray:
        """
        *Description*

        Evaluates the control law for a measured state (q, v) and a desired position,
        velocity and acceleration (q_d, v_d, vdot_d).

        *Returns*

        u: np.ndarray
            The torque for each joint, in the order of the arm's velocities.
        """
        e, e_dot = q_d - q, v_d - v
        e = np.where(self.is_continuous, (e + np.pi) % (2 * np.pi) - np.pi, e)
        r = e_dot + self.K_r * e

        tau, w_M = self.calc_nominal_torque_and_disturbance_bound(
            q, v, v_d + self.K_r * e, vdot_d + self.K_r * e_dot
        )

        r_norm = np.linalg.norm(r)
        if r_norm == 0:
            return tau

        h = self.V_M - self.calc_largest_lyapunov_value(q, r)
        gamma = max(0.0, (np.abs(r) @ w_M - self.alpha * h) / r_norm)
        return tau + gamma * r / r_norm

    def CalcArmTorques(self, context: Context, output: BasicVector):
        """
        *Description*

        Callback for the ``applied_arm_torque`` output port.
        """
        u = self.calc_joint_torques(
            q=self.arm_joint_position_port.Eval(context),
            v=self.arm_joint_velocity_port.Eval(context),
            q_d=self.desired_joint_positions_port.Eval(context),
            v_d=self.desired_joint_velocities_port.Eval(context),
            vdot_d=self.desired_joint_accelerations_port.Eval(context),
        )
        output.SetFromVector(u[self.joint_of_actuator])

    def calc_tracking_error_bounds(self, sigma_m: float) -> Tuple[np.ndarray, float]:
        """
        *Description*

        Computes the uniform bounds on the tracking error from the paper. See the
        notes of this class for the conditions under which they hold.

        *Parameters*

        sigma_m: float
            A (positive) lower bound on the eigenvalues of the arm's mass matrix for all
            configurations and all models in the uncertainty set. The paper finds this by
            sampling configurations.

        *Returns*

        position_bounds: np.ndarray
            The bound on |q_d - q| for each joint.

        velocity_bound: float
            The bound on the velocity error of every joint.
        """
        if sigma_m <= 0:
            raise ValueError(f"sigma_m must be positive; received {sigma_m}.")
        epsilon = np.sqrt(2 * self.V_M / sigma_m)
        return epsilon / self.K_r, 2 * epsilon

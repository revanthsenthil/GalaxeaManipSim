"""Physics settings for LabEnv, in one place. Lengths in m, forces in N."""
from dataclasses import asdict, dataclass

import sapien


@dataclass
class PhysicsConfig:
    physics_hz: int = 480            # must be a multiple of the control rate, so a control step lasts exactly 1/15 s
    position_iterations: int = 20
    velocity_iterations: int = 4
    contact_offset: float = 0.004    # contacts are generated this far ahead (SAPIEN's default is 0.01)
    bounce_threshold: float = 0.2    # m/s, slower impacts do not bounce
    ccd: bool = True                 # fast or thin objects cannot tunnel through the table
    grip_force: float = 40.0         # max force per finger. An assumption until the real grippers are measured
    grip_stiffness: float = 4000.0   # N/m, how firmly the two fingers stay centered
    grip_damping: float = 160.0      # N s/m: closes at grip_force / grip_damping = 0.25 m/s, the URDF's finger speed
    arm_stiffness: float = 1e5       # same arm drives as KittingEnv, tuned for G0.5's 15 Hz targets
    arm_damping: float = 4e3
    arm_effort_limits: bool = True   # cap arm torque at the URDF's effort limits
    finger_friction: float = 1.0     # rubber fingertips

    def install(self):
        """Set SAPIEN's process-wide defaults. Call before the scene is created."""
        sapien.physx.set_scene_config(gravity=[0, 0, -9.81], bounce_threshold=self.bounce_threshold, enable_pcm=True,
                                      enable_tgs=True, enable_ccd=self.ccd, enable_enhanced_determinism=True,
                                      enable_friction_every_iteration=True)
        sapien.physx.set_shape_config(contact_offset=self.contact_offset, rest_offset=0.0)
        sapien.physx.set_body_config(solver_position_iterations=self.position_iterations,
                                     solver_velocity_iterations=self.velocity_iterations, sleep_threshold=5e-5)

    def to_dict(self):
        return asdict(self)


def set_mass(actor, mass):
    """Give a dynamic actor this total mass (kg), scaling its inertia to match."""
    body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    if body is not None:
        inertia, old = body.get_inertia(), body.get_mass()
        body.set_mass(float(mass))
        body.set_inertia(inertia * (mass / old))
    return body

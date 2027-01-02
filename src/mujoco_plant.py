import numpy as np
import mujoco

class MuJoCoCartPolePlant:

    def __init__(self, xml_path: str, dt: float):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.dt = dt
        self.rail_z = 0.65  # Rail height in cartpole.xml 

        # Number of internal MuJoCo physics steps per MPC control step
        self.substeps = max(1, int(round(self.dt / self.model.opt.timestep)))

    def get_state(self) -> np.ndarray:
        return np.array([
            self.data.qpos[0],  # Cart position x
            self.data.qvel[0],  # Cart velocity x_dot
            self.data.qpos[1],  # Pole angle theta
            self.data.qvel[1],  # Pole angular velocity theta_dot
        ], dtype=float)

    def reset(self, initial_state: np.ndarray) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = initial_state[0]
        self.data.qvel[0] = initial_state[1]
        self.data.qpos[1] = initial_state[2]
        self.data.qvel[1] = initial_state[3]
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def step(self, force: float) -> np.ndarray:
        self.data.ctrl[0] = force
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        return self.get_state()
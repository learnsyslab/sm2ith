
import numpy as np
import rvo2

from sm2ith.sm2ith_staging.sm2ith_bmpc.sm2ith_simulator.src.sm2ith_simulator.robot import SimulatedRobot, Agent

class ORCA:
    def __init__(self, robot: SimulatedRobot, agents: list[Agent], time_step=0.03):
        """
        timeStep        The time step of the simulation.
                        Must be positive.
        neighborDist    The default maximum distance (center point
                        to center point) to other agents a new agent
                        takes into account in the navigation. The
                        larger this number, the longer the running
                        time of the simulation. If the number is too
                        low, the simulation will not be safe. Must be
                        non-negative.
        maxNeighbors    The default maximum number of other agents a
                        new agent takes into account in the
                        navigation. The larger this number, the
                        longer the running time of the simulation.
                        If the number is too low, the simulation
                        will not be safe.
        timeHorizon     The default minimal amount of time for which
                        a new agent's velocities that are computed
                        by the simulation are safe with respect to
                        other agents. The larger this number, the
                        sooner an agent will respond to the presence
                        of other agents, but the less freedom the
                        agent has in choosing its velocities.
                        Must be positive.
        timeHorizonObst The default minimal amount of time for which
                        a new agent's velocities that are computed
                        by the simulation are safe with respect to
                        obstacles. The larger this number, the
                        sooner an agent will respond to the presence
                        of obstacles, but the less freedom the agent
                        has in choosing its velocities.
                        Must be positive.
        radius          The default radius of a new agent.
                        Must be non-negative.
        maxSpeed        The default maximum speed of a new agent.
                        Must be non-negative.
        velocity        The default initial two-dimensional linear
                        velocity of a new agent (optional).

        ORCA first uses neighborDist and maxNeighbors to find neighbors that need to be taken into account.
        Here set them to be large enough so that all agents will be considered as neighbors.
        Time_horizon should be set that at least it's safe for one time step

        In this work, obstacles are not considered. So the value of time_horizon_obst doesn't matter.
        """
        self.name = 'ORCA'
        self.safety_space = 0
        self.neighbor_dist = 10
        self.max_neighbors = 10
        self.time_horizon = 2.0
        self.time_horizon_obst = 0.50
        self.radius = 0.3
        self.max_speed = 1
        self.time_step = time_step
        self.sim = None
        self.n_agents = 1 + len(agents)  # 1 for the robot, rest for the agents

        # setting parameters for orca simulator
        params = self.neighbor_dist, self.max_neighbors, self.time_horizon, self.time_horizon_obst
        # orca object for one human, not a simulator
        self.sim = rvo2.PyRVOSimulator(self.time_step, *params, self.radius, self.max_speed)
        # add the robot
        qr, vr = robot.joint_states() 
        self.sim.addAgent(
            tuple(qr[:2]),                           # current position of the robot
            *params,                                 # neighbor_dist, max_neighbors, time_horizon, time_horizon_obst
            robot.radius + 0.01 + self.safety_space, # radius of the robot
            self.max_speed,                          # max speed
            tuple(vr[:2])                            # current velocity of the robot
        )
        # add the agents
        for agent in agents:
            qa, va = agent.joint_states()
            self.sim.addAgent(
                tuple(qa),                               # current pos
                *params,                                 # neighbor_dist, max_neighbors, time_horizon, time_horizon_obst
                agent.radius + 0.01 + self.safety_space, # radius
                self.max_speed,                          # max speed
                tuple(va)                                # current velocity
            )
        return

    def predict(self, robot: SimulatedRobot, agents: list[Agent]):
        """
        Create a rvo2 simulation at each time step and run one step
        Python-RVO2 API: https://github.com/sybrenstuvel/Python-RVO2/blob/master/src/rvo2.pyx
        How simulation is done in RVO2: https://github.com/sybrenstuvel/Python-RVO2/blob/master/src/Agent.cpp

        Agent doesn't stop moving after it reaches the goal, because once it stops moving, the reciprocal rule is broken
        """
        # for the robot consider the middle point of the end-effector and base
        ee_pos,   _ = robot.link_pose()
        ee_vel,   _ = robot.link_velocity()
        base_pos, _ = robot.link_pose(-1)
        base_vel, _ = robot.link_velocity(-1)
        pos_r = (ee_pos + base_pos) / 2
        vel_r = (ee_vel + base_vel) / 2
        robot_rad = np.linalg.norm(ee_pos - base_pos)/2 + 0.1 # change dynamically the radius around the robot
        # Set the preferred velocity to be a vector of unit magnitude (speed) in the direction of the goal.
        speed = np.linalg.norm(vel_r)
        pref_vel = vel_r / speed if speed > 1 else vel_r

        # set orca parameters
        self.sim.setAgentPosition(0, tuple(pos_r[:2]))
        self.sim.setAgentVelocity(0, tuple(vel_r[:2]))
        self.sim.setAgentPrefVelocity(0, tuple(pref_vel))
        self.sim.setAgentRadius(0, robot_rad)
        for i, agent in enumerate(agents):
            qa, va = agent.joint_states()
            self.sim.setAgentPosition(i + 1, tuple(qa))
            self.sim.setAgentVelocity(i + 1, tuple(va))
            self.sim.setAgentPrefVelocity(i + 1, tuple(agent.goal - qa))

        self.sim.doStep()
        actions = [np.array([self.sim.getAgentVelocity(i)[0], self.sim.getAgentVelocity(i)[1]]) for i in range(self.n_agents)]
        return actions[1:]
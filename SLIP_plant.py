import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.animation as mplanimation

class SLIPPlant:
    def __init__(self, mass=1.0, l0=0.1, gravity = 9.81, k = 10, touchdown_angle = np.pi/6):
        self.m = mass
        self.l0 = l0
        self.g = gravity
        self.k = k
        self.ta = touchdown_angle
        
        self.dof = 4
        self.x = np.zeros(2*self.dof) #x, z, r, th, xdot, zdot, rdot, thdot
        self.x_foot = 0.0
        self.t = 0.0 #time

        self.t_values = []
        self.x_values = []
        self.x_foot_values = []
        self.phase_values = []

        self.phase = 0 # 0 for flying, 1 for stance

    def euler_integrator(self, t, x, dt, tau):
        """
        Implement Forward Euler Integration for a time-step dt and state y
        y = [pos, vel]
        """
        integ = self.f(t, x, tau)
        x_new = x + dt*integ
        return x_new

    def runge_integrator(self, t, x, dt, tau):
        """
        Bonus: Implement a fourth order Runge-Kutta Integration scheme
        """

        k1 = self.f(t, x, tau)
        k2 = self.f(t + 0.5*dt, x + 0.5*dt*k1, tau)
        k3 = self.f(t + 0.5*dt, x + 0.5*dt*k2, tau)
        k4 = self.f(t + dt, x + dt*k3, tau)
        integ = (k1 + 2*(k2 + k3) + k4) / 6.0
    
        x_new = x + dt*integ
    
        return x_new

    def step(self, tau, dt, integrator="euler"):

        if self.collision_detection():
            self.reset_map()
        
        if integrator == "runge_kutta":
            self.x = self.runge_integrator(self.t, self.x, dt, tau)
        elif integrator == "euler":
            self.x = self.euler_integrator(self.t, self.x, dt, tau)
        self.t += dt

        # Store the time series output
        self.t_values.append(self.t)
        self.x_values.append(self.x.copy())
        self.tau_values.append(tau)

        self.x_foot_values.append(self.x_foot)
        self.phase_values.append(self.phase)

    def set_state(self, time, x):
        self.x = x
        self.t = time

    def get_state(self):
        return self.t, self.x

    def forward_kinematics(self, pos, phase, x_foot):
        """
        forward kinematics, origin at fixed point
        """

        if phase == 0: # Flight
            x, z, dx, dz = pos
            theta = self.ta
            r = self.l0
            ee_pos = np.array([x - (r) * np.sin(theta),
                              z - (r) * np.cos(theta)])
            
            
        if phase == 1: # Stance
            theta, r, dtheta, dr = pos
            x = (r) * np.sin(theta) + x_foot
            z = (r) * np.cos(theta)
            ee_pos = np.array([x_foot, 0.0])

        center = np.array([x, z])

        return ee_pos, center

    def simulate(self, t0, x0, tf, dt, controller=None, integrator="euler"):
        self.phase = 0
        self.set_state(t0, x0)

        self.t_values = []
        self.x_values = []
        self.x_foot_values = []
        self.tau_values = []
        self.phase_values = []
        self.x_foot = 0.0
        
        while(self.t <= tf):
            if controller is not None:
                tau = controller.get_control_output(self.x)
            else:
                tau = 0
            self.step(tau, dt, integrator=integrator)

        return self.t_values, self.x_values, self.tau_values

    def animate_from_data(self, Tsim, Xsim, params=None,
                          dt=0.01, fps=30, save_video=False, skip=1):
    
        self.t_values = Tsim
        self.x_values = np.array(Xsim)
        self.phase_values = np.array(self.phase_values)
    
        # trajectory storage
        self.x_traj = []
        self.z_traj = []
    
        fig, (self.animation_ax, self.ps_ax) = plt.subplots(1, 2, figsize=(12, 6))
        self.animation_plots = []
    
        # Plot elements
        leg_line, = self.animation_ax.plot([], [], lw=2, color='black')
        body_mass, = self.animation_ax.plot([], [], 'o', color='blue', markersize=10)
        foot_mass, = self.animation_ax.plot([], [], 'o', color='red', markersize=6)
        traj_line, = self.animation_ax.plot([], [], '--', color='gray', alpha=0.5)
    
        self.animation_plots.extend([leg_line, body_mass, foot_mass, traj_line])
        # Phase space plot
        ps_plot, = self.ps_ax.plot([], [], "-", lw=1.0, color="blue")
        self.animation_plots.append(ps_plot)
        
        num_steps = len(Tsim)
        frames = range(0, num_steps, skip)
    
        animation = FuncAnimation(
            fig,
            self._animation_step,
            frames=frames,
            init_func=self._animation_init,
            blit=True,
            repeat=False,
            interval=(dt * skip) * 1000
        )
    
        if save_video:
            writer = mplanimation.writers['ffmpeg'](fps=fps, bitrate=1800)
            animation.save("slip.mp4", writer=writer)
    
        return animation
    
    
    def _animation_init(self):
        state = self.x_values[-1]
        x, z, r, th = state[0:4]
        self.animation_ax.set_aspect('equal', 'box')
        self.animation_ax.set_xlim(-0.1, np.max(self.x_values[:, 0])+self.l0)
        self.animation_ax.set_ylim(0, 2)
        self.animation_ax.set_xlabel("x (m)")
        self.animation_ax.set_ylabel("z (m)")
        self.animation_ax.set_title("SLIP Model Animation")
        self.animation_ax.grid(True)
    
        for plot in self.animation_plots:
            plot.set_data([], [])

        self._ps_init()
        return self.animation_plots
    
    
    def _animation_step(self, i):
        state = self.x_values[i]
    
        x, z, r, th = state[0:4]
    
        leg_line = self.animation_plots[0]
        body_mass = self.animation_plots[1]
        foot_mass = self.animation_plots[2]
        traj_line = self.animation_plots[3]
    
        # Forward kinematics
        foot, body = self.forward_kinematics(state, self.phase_values[i], self.x_foot_values[i])
    
        leg_line.set_data([body[0], foot[0]], [body[1], foot[1]])
    
        # --- MASSES ---
        body_mass.set_data([body[0]], [body[1]])
        foot_mass.set_data([foot[0]], [foot[1]])
    
        # --- TRAJECTORY ---
        self.x_traj.append(body[0])
        self.z_traj.append(body[1])
        traj_line.set_data(self.x_traj, self.z_traj)
        
        self._ps_update(i)
        return self.animation_plots

    def _ps_init(self):
        """
        init of the phase space animation plot
        """
        self.ps_ax.set_xlim(-1, 5)
        self.ps_ax.set_ylim(-3, 3)
        self.ps_ax.set_xlabel("z")
        self.ps_ax.set_ylabel("dz")
        self.animation_plots[-1].set_data([], [])
        return self.animation_plots

    def _ps_update(self, i):
        """
        update of the phase space animation plot
        """
        data = np.array(self.x_values)[:i+1, :]
        a, b, da, db = data.T
        self.animation_plots[-1].set_data(
            np.asarray(da),
            np.asarray(db)
        )
        return self.animation_plots

    def plot_energy(self):
        t = self.t_values
    
        Kt = np.zeros(len(t))
        Vt = np.zeros(len(t))
        Et = np.zeros(len(t))
    
        m = self.m
        g = self.g
        k = self.k
        l0 = self.l0
    
        for i in range(len(t)):
    
            if self.phase_values[i] == 1:
                th, r, dth, dr = self.x_values[i]
                Vs = 0.5 * k * (l0 - r)**2
                Vg = m*g*r*np.cos(th)
                Kt[i] = 0.5 * m * (dr**2 + (r**2) * dth**2)
                
            else: # Flight phase
                x, z, dx, dz = self.x_values[i]
                Vs = 0.0
                Kt[i] = 0.5 * m * (dz**2 + dx**2)
                Vg = m * g * z
    
            Vt[i] = Vg + Vs
    
            Et[i] = Kt[i] + Vt[i]
    
        plt.figure()
        plt.plot(t, Kt, label="Kinetic energy")
        plt.plot(t, Vt, label="Potential energy")
        plt.plot(t, Et, label="Total energy")
    
        plt.xlabel("Time (s)")
        plt.ylabel("Energy (J)")
        plt.legend()
        plt.grid(True)
        plt.show()

    def plot_phase(self):
        plt.plot(self.t_values, self.phase_values)
        plt.show()

def plot_timeseries_SLIP(T, X, U=None):
    plt.plot(T, np.asarray(X).T[0], label="x")
    plt.plot(T, np.asarray(X).T[1], label="z")
    plt.plot(T, np.asarray(X).T[2], label="r")
    plt.plot(T, np.asarray(X).T[3], label="theta")
    if U is not None:
        plt.plot(T, U, label="u")
    plt.legend(loc="best")
    plt.show()
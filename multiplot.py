import os
import argparse

import numpy as np
import matplotlib.pyplot as plt

import rclpy
from mapUtilities import mapManipulator
from utilities import FileReader, normalize_angles


# Plots for the evaluation:
#   python3 plot_eval.py              eval.csv (from eval_logger.py)
#   python3 plot_eval.py --pid        also the PID logs linear.csv and angular.csv
#   python3 plot_eval.py --save       write PNGs instead of opening windows
#
# Figure 1: the trajectories of the ground truth, the wheel odometry and the localization on the map
# Figure 2: the position and heading errors of the wheel odometry and the localization over time



def load(filename):
    headers, rows = FileReader(filename).read_file()
    data=np.array(rows)
    return {h: data[:, i] for i, h in enumerate(headers)}


# The wheel odometry starts at the spawn pose. To compare it fairly with the ground truth, the
# trajectory is moved so that its first sample sits exactly on the first ground truth sample:
# the rest is drift.
def align(x, y, th, x0, y0, th0):
    dth=th0 - th[0]
    c, s = np.cos(dth), np.sin(dth)
    dx, dy = x - x[0], y - y[0]
    return x0 + c * dx - s * dy, y0 + s * dx + c * dy, normalize_angles(th + dth)



def plot_errors(filenames, save):
    # Load the map once.
    rclpy.init()
    m_utilites = mapManipulator("arena.yaml")
    allObstacles = np.array(m_utilites.getAllObstacles())
    rclpy.try_shutdown()

    # Create the figures once, before plotting either run.
    fig1, ax = plt.subplots(figsize=(8, 6.5))
    ax.plot(allObstacles[:, 0], allObstacles[:, 1],
            ".", color="0.4", ms=2, label="obstacles")

    fig2, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

    for i, filename in enumerate(filenames):
        d = load(filename)
        t = d["stamp"] - d["stamp"][0]

        # Use the parent folder as the label if both files are named eval.csv.
        label = os.path.basename(os.path.dirname(os.path.abspath(filename)))
        color = ["red", "blue", "green"][i % 3]

        ox, oy, oth = align(
            d["odom_x"], d["odom_y"], d["odom_th"],
            d["gt_x"][0], d["gt_y"][0], d["gt_th"][0]
        )

        e_odom = np.hypot(ox - d["gt_x"], oy - d["gt_y"])
        e_loc = np.hypot(d["loc_x"] - d["gt_x"],
                         d["loc_y"] - d["gt_y"])
        eth_odom = np.abs(normalize_angles(oth - d["gt_th"]))
        eth_loc = np.abs(normalize_angles(d["loc_th"] - d["gt_th"]))

        print(f"\n{label}: {len(t)} samples over {t[-1]:.1f} s")
        print(f"  localization position error: mean {e_loc.mean():.3f} m, "
              f"max {e_loc.max():.3f} m, final {e_loc[-1]:.3f} m")
        print(f"  localization heading error: mean {eth_loc.mean():.3f} rad, "
              f"max {eth_loc.max():.3f} rad")

        # Each run has its own ground truth, odometry, and localization.
        ax.plot(d["gt_x"], d["gt_y"], color=color, linestyle=":",
                lw=2, label=f"{label}: ground truth")
        # ax.plot(ox, oy, color=color, linestyle="--",
        #         lw=1.5, label=f"{label}: odometry")
        ax.plot(d["loc_x"], d["loc_y"], color=color, linestyle="-",
                lw=1.2, label=f"{label}: localization")
        ax.plot(d["loc_x"][0], d["loc_y"][0], "o",
        color=color, markersize=8, label=f"{label}: start")
        ax.plot(d["loc_x"][-1], d["loc_y"][-1], "X",
        color=color, markersize=8, label=f"{label}: goal")

        ax1.plot(t, e_odom, color=color, linestyle="--",
                 label=f"{label}: odometry")
        ax1.plot(t, e_loc, color=color, linestyle="-",
                 label=f"{label}: localization")
        ax2.plot(t, eth_odom, color=color, linestyle="--")
        ax2.plot(t, eth_loc, color=color, linestyle="-")

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Trajectories")
    ax.legend(loc="best")
    fig1.tight_layout()

    ax1.set_ylabel("position error [m]")
    ax1.legend()
    ax1.grid(True)
    ax2.set_ylabel("|heading error| [rad]")
    ax2.set_xlabel("time since start of each run [s]")
    ax2.grid(True)
    fig2.tight_layout()

    if save:
        fig1.savefig("trajectories.png", dpi=120)
        fig2.savefig("errors.png", dpi=120)
        print("saved trajectories.png, errors.png")


def plot_goal_b_position_error(filenames, save):
    if len(filenames) != 3:
        raise ValueError("--goal-b requires exactly three evaluation files")
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["Default particle filter", "Modified configuration 1", "Modified configuration 2"]
    for filename, label, color in zip(filenames, labels, ["red", "blue", "green"]):
        d = load(filename)
        t = d["stamp"] - d["stamp"][0]  # eval_logger records simulation time in seconds
        error = np.hypot(d["loc_x"] - d["gt_x"], d["loc_y"] - d["gt_y"])
        ax.plot(t, error, color=color, label=f"{label} ({os.path.basename(os.path.dirname(os.path.abspath(filename)))})")
    ax.set_xlabel("Elapsed simulation time [s]")
    ax.set_ylabel("Position error [m]")
    ax.set_title("Goal B: particle filter position error")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    if save:
        fig.savefig("goal-b-position-error.png", dpi=150)
        print("saved goal-b-position-error.png")


def plot_motion_trajectories(filenames, speeds, durations, save):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, filename, motion, speed, duration in zip(
            axes, filenames, ("Forward", "Lateral"), speeds, durations):
        d = load(filename)
        ox, oy, _ = align(d["odom_x"], d["odom_y"], d["odom_th"],
                          d["gt_x"][0], d["gt_y"][0], d["gt_th"][0])
        ax.plot(d["gt_x"], d["gt_y"], color="blue", label="Ground truth")
        ax.plot(ox, oy, color="red", linestyle="--", label="Wheel odometry")
        ax.plot(d["gt_x"][0], d["gt_y"][0], "go", label="Start")
        ax.plot(d["gt_x"][-1], d["gt_y"][-1], "kx", label="End")
        ax.set_title(f"{motion} motion\nCommanded speed: {speed:g} m/s; duration: {duration:g} s")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True)
        ax.legend()
    fig.tight_layout()
    if save:
        fig.savefig("motion-trajectories.png", dpi=150)
        print("saved motion-trajectories.png")


def plot_pid(save):

    files=[f for f in ("linear.csv", "angular.csv") if os.path.exists(f)]
    if not files:
        print("no PID logs found")
        return

    fig, axes = plt.subplots(len(files), 1, sharex=True, figsize=(8, 2.6 * len(files)))
    axes=np.atleast_1d(axes)
    t0=min(load(f)["stamp"][0] for f in files)

    for ax, f in zip(axes, files):
        d=load(f)
        t=(d["stamp"] - t0) / 1e9               # the PID logs stamps in nanoseconds
        for key in ("e", "e_dot", "e_int"):
            ax.plot(t, d[key], label=key)
        ax.set_title(f)
        ax.grid(True)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("time [s]")
    fig.tight_layout()
    if save:
        fig.savefig("pid.png", dpi=120)
        print("saved pid.png")



if __name__=="__main__":
    argParser=argparse.ArgumentParser(description="plots for the evaluation")
    argParser.add_argument("files", nargs="+", help="evaluation CSV files to plot")
    argParser.add_argument("--goal-b", action="store_true", help="plot position error for default and two modified Goal B runs")
    argParser.add_argument("--motion", action="store_true", help="compare forward and lateral motion trajectories")
    argParser.add_argument("--speeds", nargs=2, type=float, metavar=("FORWARD", "LATERAL"), help="commanded speeds in m/s")
    argParser.add_argument("--durations", nargs=2, type=float, metavar=("FORWARD", "LATERAL"), help="command durations in seconds")
    argParser.add_argument("--pid", action="store_true", help="also plot linear.csv and angular.csv")
    argParser.add_argument("--save", action="store_true", help="save PNGs instead of showing windows")
    args=argParser.parse_args()

    if args.save:
        plt.switch_backend("Agg")
    if args.motion:
        if args.goal_b or len(args.files) != 2 or args.speeds is None or args.durations is None:
            argParser.error("--motion requires two files, --speeds FORWARD LATERAL, and --durations FORWARD LATERAL")
        plot_motion_trajectories(args.files, args.speeds, args.durations, args.save)
    elif args.goal_b:
        if len(args.files) != 3:
            argParser.error("--goal-b requires exactly three files: default, modified 1, modified 2")
        plot_goal_b_position_error(args.files, args.save)
    else:
        plot_errors(args.files, args.save)
    if args.pid:
        plot_pid(args.save)
    if not args.save:
        plt.show()

"""Build the RMUL2027 Real2Sim MuJoCo MJCF model with:
- Official RMUL2027 3V3 arena meshes (converted upright from STEP, floor at z=0)
- 27sentry_v2 corrected URDF meshes (exact URDF rpy->quat transforms!) + real identified dynamics
  (J_yaw=0.0523 kg*m^2, GM6020 torque limits, calibrated HikRobot 720x540 camera)
- Rotating Red 3 target (4 standard 135x56mm armor plates, r=0.25m, 15 deg tilt, glowing LED bars)
- Pool of 17mm fluorescent green ballistic projectiles (v0=20.7 m/s, real MuJoCo gravity & collision)
"""
import os
import math
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco

SIM_DIR = r"e:\RM\sp_vision_25_kaiwu\sim_mujoco"
SCENE_XML = os.path.join(SIM_DIR, "sentry_rm27_real2sim.xml")

SENTRY_POS = (0.60, 2.40, 0.0)
TARGET_POS = (4.00, 2.40, 0.0)  # 3.40 m wide-open lane inside RMUL2027 3V3 arena
NUM_BULLETS = 36


def urdf_rpy_to_mj_quat(r: float, p: float, y: float) -> str:
    """Convert URDF extrinsic XYZ (roll, pitch, yaw) to MuJoCo 'w x y z' quaternion."""
    # SciPy lower-case 'xyz' = extrinsic X->Y->Z = Rz(y) @ Ry(p) @ Rx(r) = ROS/URDF rpy!
    q_xyzw = Rotation.from_euler("xyz", [r, p, y]).as_quat()
    return f"{q_xyzw[3]:.6f} {q_xyzw[0]:.6f} {q_xyzw[1]:.6f} {q_xyzw[2]:.6f}"


def build_xml() -> str:
    s_pos = SENTRY_POS
    t_pos = TARGET_POS

    # Exact URDF visual/joint quaternions from 27sentry_v2.urdf
    q_chassis = urdf_rpy_to_mj_quat(0.023955910013785, -0.04816177023447, 0.78210249482679)
    q_gimbal_vis = urdf_rpy_to_mj_quat(1.5707963267949, 0.0, 1.5707963267949)
    q_mid_mount = urdf_rpy_to_mj_quat(0.0, 1.0471558687341, 1.5709641676594)
    q_mid_vis = urdf_rpy_to_mj_quat(2.6179521894296, 0.00014535095418156, -1.5708802532864)
    q_t100_mount = urdf_rpy_to_mj_quat(0.78539816339745, 0.0, 0.0)
    q_t100_vis = urdf_rpy_to_mj_quat(1.5707947906755, 0.00077521718587303, -3.1408174304759)

    # 4 armor plates on rotating Red 3 target (r=0.25m, height z=0.22m, 15 deg inward tilt)
    armor_bodies = []
    r_armor = 0.25
    z_armor = 0.22
    for idx in range(4):
        ang = idx * (math.pi / 2.0)
        ax = r_armor * math.cos(ang)
        ay = r_armor * math.sin(ang)
        q_arm = urdf_rpy_to_mj_quat(0.0, 0.0, ang)
        q_tilt = urdf_rpy_to_mj_quat(0.0, -0.261799, 0.0)  # 15 deg upward tilt
        # Plate local +X = outward normal; facing the plate from +X, right side is +Y -> vertical spine of '3' at y=+0.014
        armor_bodies.append(f"""
        <body name="target_armor_{idx}" pos="{ax:.4f} {ay:.4f} {z_armor:.4f}" quat="{q_arm}">
          <body name="target_plate_{idx}" quat="{q_tilt}">
            <geom name="armor_panel_{idx}" type="box" size="0.007 0.0675 0.0625"
                  rgba="0.11 0.11 0.14 1" contype="2" conaffinity="1" mass="0.18"/>
            <geom name="armor_lb_l_{idx}" type="box" pos="0.008 0.0675 0" size="0.004 0.0055 0.028"
                  material="red_led_mat" contype="0" conaffinity="0"/>
            <geom name="armor_lb_r_{idx}" type="box" pos="0.008 -0.0675 0" size="0.004 0.0055 0.028"
                  material="red_led_mat" contype="0" conaffinity="0"/>
            <!-- Crisp white '3' centered on armor panel -->
            <geom name="armor_num_top_{idx}" type="box" pos="0.0075 0 0.020" size="0.001 0.016 0.0045"
                  rgba="0.97 0.97 0.99 1" contype="0" conaffinity="0"/>
            <geom name="armor_num_mid_{idx}" type="box" pos="0.0075 0.002 0.0" size="0.001 0.014 0.0045"
                  rgba="0.97 0.97 0.99 1" contype="0" conaffinity="0"/>
            <geom name="armor_num_bot_{idx}" type="box" pos="0.0075 0 -0.020" size="0.001 0.016 0.0045"
                  rgba="0.97 0.97 0.99 1" contype="0" conaffinity="0"/>
            <geom name="armor_num_side_{idx}" type="box" pos="0.0075 0.013 0.0" size="0.001 0.0045 0.024"
                  rgba="0.97 0.97 0.99 1" contype="0" conaffinity="0"/>
            <site name="armor_center_{idx}" pos="0.008 0 0" size="0.005" rgba="1 1 0 0"/>
          </body>
        </body>""")
    armors_xml = "\n".join(armor_bodies)

    # Pool of 17mm fluorescent green projectiles stored under floor until fired
    bullet_bodies = []
    for i in range(NUM_BULLETS):
        bx = -5.5 + (i % 18) * 0.08
        by = -4.0 + (i // 18) * 0.08
        bullet_bodies.append(f"""
    <body name="bullet_{i}" pos="{bx:.2f} {by:.2f} -0.50">
      <freejoint name="bullet_j_{i}"/>
      <inertial pos="0 0 0" mass="0.0032" diaginertia="9.2e-8 9.2e-8 9.2e-8"/>
      <geom name="bullet_g_{i}" type="sphere" size="0.0085"
            material="bullet_mat"
            contype="1" conaffinity="2" solref="0.004 0.55" friction="0.15 0.005 0.001"/>
    </body>""")
    bullets_xml = "\n".join(bullet_bodies)

    # Calibrated HikRobot MV-CS004-10UC (720x540, fy=897.00 -> fovy = 33.51 deg)
    fovy_deg = math.degrees(2.0 * math.atan(540.0 / (2.0 * 897.0013)))

    xml = f"""<mujoco model="sentry_rm27_real2sim">
  <compiler angle="radian" meshdir="{SIM_DIR.replace(os.sep, '/')}"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="RK4"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight diffuse="0.72 0.72 0.75" ambient="0.34 0.34 0.38" specular="0.2 0.2 0.2"/>
    <quality shadowsize="2048"/>
    <map znear="0.05" zfar="45"/>
  </visual>

  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" rgb1="0.76 0.82 0.90" rgb2="0.18 0.22 0.28"
             width="256" height="256"/>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.28 0.30 0.34" rgb2="0.33 0.35 0.39"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="24 16" reflectance="0.06"/>
    <material name="arena_wall_mat" rgba="0.62 0.65 0.70 1" specular="0.12" shininess="0.15"/>
    <material name="chassis_mat" rgba="0.25 0.33 0.44 1" specular="0.35"/>
    <material name="gimbal_mat" rgba="0.82 0.86 0.94 1" specular="0.45"/>
    <material name="lidar_mat" rgba="0.06 0.78 0.84 1" specular="0.5"/>
    <material name="t100_mat" rgba="0.96 0.46 0.08 1" specular="0.3"/>
    <material name="red_led_mat" rgba="1.0 0.08 0.08 1" emission="0.95"/>
    <material name="bullet_mat" rgba="0.25 1.0 0.25 1" emission="0.95"/>

    <mesh name="arena_walls" file="assets/arena/RMUL2027_3V3_V1.0.0_part1.stl"/>
    <mesh name="sentry_chassis" file="assets/sentry_v2/chassis_preview.STL"/>
    <mesh name="sentry_gimbal" file="assets/sentry_v2/gimbal_preview.STL"/>
    <mesh name="sentry_mid360" file="assets/sentry_v2/mid360s.STL"/>
    <mesh name="sentry_t100" file="assets/sentry_v2/T100.STL"/>
  </asset>

  <worldbody>
    <light pos="2 2 8" dir="0 0 -1" diffuse="0.85 0.85 0.88" castshadow="true"/>
    <light pos="-3 -2 5" dir="0.4 0.3 -0.85" diffuse="0.45 0.48 0.52" castshadow="false"/>

    <!-- Collision ground plane slightly above arena slab -->
    <geom name="ground" type="plane" pos="0 0 0.004" size="12 10 0.1" material="floor_mat" contype="2" conaffinity="1"/>

    <!-- Official RMUL2027 3V3 Arena upright geometry (walls, ramps, covers, central highland) -->
    <body name="rmul2027_arena" pos="0 0 0">
      <geom name="arena_walls_vis" type="mesh" mesh="arena_walls" material="arena_wall_mat" contype="0" conaffinity="0"/>
    </body>

    <!-- Multi-angle Cameras (overview, over-the-shoulder shooter, Red 3 close-up) -->
    <camera name="arena_overview" pos="2.3 -0.4 3.0" xyaxes="1 0 0 0 0.68 0.73" fovy="48"/>
    <camera name="side_shooter" pos="-0.45 1.45 0.92" xyaxes="0.29 -0.96 0 0.24 0.07 0.97" fovy="44"/>
    <camera name="target_closeup" pos="2.95 1.45 0.50" xyaxes="0.68 -0.73 0 0.16 0.15 0.98" fovy="32"/>

    <!-- ==================== 27SENTRY_V2 ROBOT (Real2Sim Identified Dynamics) ==================== -->
    <body name="sentry_base_footprint" pos="{s_pos[0]:.3f} {s_pos[1]:.3f} {s_pos[2]:.3f}">
      <body name="sentry_base_link" pos="0 0 0.081866">
        <body name="sentry_chassis" pos="0 0 0">
          <inertial pos="0.0209 -0.0001 0.0244" mass="5.237" diaginertia="0.0984 0.1014 0.1748"/>
          <geom name="chassis_vis" type="mesh" mesh="sentry_chassis" material="chassis_mat"
                pos="0.061096 -0.183486 0.025685" quat="{q_chassis}"
                contype="0" conaffinity="0"/>

          <!-- Yaw Joint: Real identified J_yaw = 0.0523 kg*m^2, slip-ring damping = 0.065 N*m*s/rad -->
          <body name="gimbal_yaw_body" pos="0 0 0.110246">
            <joint name="gimbal_yaw" type="hinge" axis="0 0 1" damping="0.045" frictionloss="0.025"/>
            <inertial pos="0.029 -0.002 0.120" mass="2.53" diaginertia="0.025 0.030 0.0523"/>

            <!-- Real 27sentry_v2 Gimbal + Mid360 + T100 meshes (exact URDF quaternions) -->
            <geom name="gimbal_vis" type="mesh" mesh="sentry_gimbal" material="gimbal_mat"
                  pos="-0.143544 -0.075006 0" quat="{q_gimbal_vis}"
                  contype="0" conaffinity="0"/>
            <body name="mid360s_mount" pos="0.009895 0.140741 0.171694" quat="{q_mid_mount}">
              <geom name="mid360_vis" type="mesh" mesh="sentry_mid360" material="lidar_mat"
                    pos="0.039630 0.039393 -0.052606" quat="{q_mid_vis}"
                    contype="0" conaffinity="0"/>
            </body>
            <body name="t100_mount" pos="-0.036124 -0.149110 0.137680" quat="{q_t100_mount}">
              <geom name="t100_vis" type="mesh" mesh="sentry_t100" material="t100_mat"
                    quat="{q_t100_vis}"
                    contype="0" conaffinity="0"/>
            </body>

            <!-- Pitch Joint (positive pitch = nose down, matching sp_vision_25 convention: -bullet_traj.pitch aims UP) -->
            <body name="gimbal_pitch_body" pos="0.02 0 0.145">
              <joint name="gimbal_pitch" type="hinge" axis="0 1 0" range="-0.45 0.35" damping="0.02"/>
              <inertial pos="0.05 0 0" mass="0.35" diaginertia="0.001 0.0025 0.0025"/>

              <geom name="barrel_tube" type="cylinder" fromto="0.0 0 0 0.30 0 0" size="0.014"
                    rgba="0.14 0.15 0.18 1" contype="0" conaffinity="0"/>
              <geom name="aim_laser" type="cylinder" fromto="0.30 0 0 3.55 0 0" size="0.0022"
                    rgba="0.0 1.0 0.9 0.25" contype="0" conaffinity="0"/>
              <site name="muzzle_site" pos="0.31 0 0" size="0.008" rgba="0 1 0 0.8"/>

              <!-- Calibrated HikRobot MV-CS004-10UC (exact 2026-12-14 t_camera2gimbal & R_camera2gimbal: pitch +5.18d, yaw -0.61d) -->
              <camera name="hikrobot_cam" pos="0.114200 -0.014499 0.096454"
                      xyaxes="-0.010307 -0.999938 -0.004218 -0.090407 -0.003270 0.995900" fovy="{fovy_deg:.3f}"/>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- ==================== ROTATING RED 3 TARGET ROBOT ==================== -->
    <body name="target_base" pos="{t_pos[0]:.3f} {t_pos[1]:.3f} {t_pos[2]:.3f}">
      <joint name="target_spin" type="hinge" axis="0 0 1" damping="0.0"/>
      <inertial pos="0 0 0.18" mass="8.0" diaginertia="0.2 0.2 0.25"/>
      <geom name="target_hub" type="cylinder" pos="0 0 0.12" size="0.11 0.10"
            rgba="0.24 0.25 0.28 1" contype="2" conaffinity="1"/>
      <geom name="target_arm_x" type="box" pos="0 0 0.15" size="0.24 0.025 0.018"
            rgba="0.72 0.74 0.78 1" contype="2" conaffinity="1"/>
      <geom name="target_arm_y" type="box" pos="0 0 0.15" size="0.025 0.24 0.018"
            rgba="0.72 0.74 0.78 1" contype="2" conaffinity="1"/>
      <site name="target_center_site" pos="0 0 0.22" size="0.01" rgba="1 0 0 0"/>
      {armors_xml}
    </body>

    <!-- ==================== 17mm FLUORESCENT BULLET POOL ==================== -->
    {bullets_xml}
  </worldbody>

  <actuator>
    <!-- GM6020 Yaw torque motor (calibrated to match real v27 -0.50 rad/s reversal & 26.6 rad/s^2 step ID) -->
    <motor name="yaw_torque" joint="gimbal_yaw" gear="1" ctrllimited="true" ctrlrange="-2.2 2.2"/>
    <motor name="pitch_torque" joint="gimbal_pitch" gear="1" ctrllimited="true" ctrlrange="-1.5 1.5"/>
    <velocity name="target_spin_vel" joint="target_spin" kv="50.0"/>
  </actuator>
</mujoco>
"""
    with open(SCENE_XML, "w", encoding="utf-8") as f:
        f.write(xml)
    return SCENE_XML


if __name__ == "__main__":
    p = build_xml()
    m = mujoco.MjModel.from_xml_path(p)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(f"Loaded MuJoCo model cleanly! nbody={m.nbody}, njnt={m.njnt}, ngeom={m.ngeom}, nu={m.nu}")

    import imageio.v2 as imageio
    r = mujoco.Renderer(m, height=540, width=720)
    imgs = []
    for cam in ("arena_overview", "side_shooter", "target_closeup", "hikrobot_cam"):
        r.update_scene(d, camera=cam)
        imgs.append(r.render().copy())
    r.close()
    grid = np.vstack([np.hstack(imgs[:2]), np.hstack(imgs[2:])])
    out = os.path.join(SIM_DIR, "scene_sanity_grid.png")
    imageio.imwrite(out, grid)
    print("Saved sanity grid:", out, grid.shape)

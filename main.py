import cv2
from ultralytics import YOLO
import time

import numpy as np

import mujoco
import mujoco.viewer
import numpy as np

#Mujuco Config 
# create individual robot limbs
def create_limb(name, x, z, upper, lower):
    return f"""
    <body name="{name}" pos="{x} 0 {z}">

        <joint name="{name}_base" type="ball"/>

        <geom type="capsule"
              fromto="0 0 0 0 0 {-upper}"
              size="0.045"/>

        <body pos="0 0 {-upper}">

            <joint name="{name}_bend"
                   type="hinge"
                   axis="1 0 0"/>

            <geom type="capsule"
                  fromto="0 0 0 0 0 {-lower}"
                  size="0.035"/>

        </body>
    </body>
    """


# define humanoid
xml = f"""
<mujoco>
    <option gravity="0 0 0"/>

    <worldbody>

        <light pos="0 -2 4"/>

        <geom type="plane" size="5 5 0.1"
              rgba="0.2 0.2 0.2 1"/>

        <!-- movable pelvis -->
        <body name="pelvis" pos="0 0 0.895">

            <freejoint name="root"/>

            <geom type="capsule"
                  fromto="-0.1 0 0 0.1 0 0"
                  size="0.07"/>

            <!-- legs attached to pelvis -->
            {create_limb("left_leg", 0.1, 0, 0.43, 0.43)}
            {create_limb("right_leg", -0.1, 0, 0.43, 0.43)}

            <!-- movable torso -->
            <body name="torso">

                <joint name="spine" type="ball"/>

                <geom type="box"
                      pos="0 0 0.25"
                      size="0.18 0.1 0.24"/>

                <!-- arms attached to torso -->
                {create_limb("left_arm", 0.22, 0.45, 0.3, 0.27)}
                {create_limb("right_arm", -0.22, 0.45, 0.3, 0.27)}

                <!-- movable head -->
                <geom type="capsule" fromto="0 0 .47 0 0 .57" size=".045"/>

                <body name="head" pos="0 0 .61">

                    <joint name="head_x" type="slide" axis="1 0 0"/>
                    <joint name="head_y" type="slide" axis="0 1 0"/>
                    <joint name="head_z" type="slide" axis="0 0 1"/>

                    <joint name="neck" type="ball"/>

                    <geom type="sphere" size=".12"/>

                    <!-- nose -->
                    <geom name="nose" type="sphere"
                        pos="0 -.115 -.026"
                        size=".02" rgba=".1 .3 .9 1"/>

                    <!-- eyes -->
                    <geom name="left_eye" type="sphere"
                        pos=".033 -.115 .013"
                        size=".012" rgba="0 0 0 1"/>

                    <geom name="right_eye" type="sphere"
                        pos="-.033 -.115 .013"
                        size=".012" rgba="0 0 0 1"/>

                </body>

            </body>

        </body>

    </worldbody>
</mujoco>
"""

# initialize mujoco
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

viewer = mujoco.viewer.launch_passive(model, data)



# position camera
with viewer.lock():
    viewer.cam.distance = 3
    viewer.cam.azimuth = 90
    viewer.cam.elevation = -10
    viewer.cam.lookat[:] = [0, 0, 1]


# map yolo keypoints to robot limbs
joint_mapping = {
    "left_arm": (5, 7, 9),
    "right_arm": (6, 8, 10),
    "left_leg": (11, 13, 15),
    "right_leg": (12, 14, 16)
}

# store initial position
hip_origin = None

# calculate rotation relative to parent body
def orient(q, parent, side, up):
    back = np.cross(up, side)
    length = np.linalg.norm(back)

    if length > 1e-7:
        y = back / length
        z = up / np.linalg.norm(up)
        x = np.cross(y, z)

        world = np.column_stack((x, y, z))

        # convert world rotation into local rotation
        local_rotation = parent.T @ world

        mujoco.mju_mat2Quat(q, local_rotation.flatten())
        return world

    # maintain previous rotation if keypoints are missing
    local = np.empty(9)

    mujoco.mju_quat2Mat(local, q)

    return parent @ local.reshape(3, 3)

##Shout out to astra for this function
shoulder_ref = None
def update_robot(joints, pose):
    global shoulder_ref

    if len(joints) == 0 or len(pose) == 0:
        return
    # get first detected person
    person = joints[0].astype(np.float64)
    # convert camera coordinates into mujoco coordinates
    person = person[:, [0, 2, 1]] * [1, 1, -1]
    # calculate center of shoulders
    shoulders = (person[5] + person[6]) / 2
    root = data.joint("root").qpos
    # maintain neutral pelvis rotation
    pelvis = np.eye(3)

    # extract original 2D shoulder coordinates
    left, right = pose[0, [5, 6]]
    dx, dy = left[:2] - right[:2]
    width = np.hypot(dx, dy)

    valid = (
        np.isfinite([left, right]).all()
        and min(left[2], right[2]) >= 0.5
        and width > 1
    )

    # calculate torso inclination using shoulder positions
    side = np.array([dx, 0.0, -dy]) if valid else np.zeros(3)
    if side[0] < 0:
        side *= -1
    up = np.cross(side, [0, 1, 0])

    # calculate torso rotation
    torso = orient(
        data.joint("spine").qpos,
        pelvis,
        side,
        up
    )

    # move entire robot based on horizontal shoulder displacement
    if valid:
        mid_x = (left[0] + right[0]) / 2
        # establish initial position and pixel to meter ratio
        if shoulder_ref is None:
            shoulder_ref = (mid_x, 0.44 / width)

        x0, scale = shoulder_ref
        displacement = (mid_x - x0) * scale
        # compensate for torso leaning
        root[0] = (
            model.qpos0[0]
            + displacement
            - 0.45 * torso[0, 2]
        )

    # three central facial keypoints
    nose = person[0]
    left_eye = person[1]
    right_eye = person[2]

    # check that all three keypoints are present
    if np.isfinite([nose, left_eye, right_eye]).all():

        # calculate center of face
        face_center = (nose + left_eye + right_eye) / 3

        # calculate midpoint between eyes
        eye_center = (left_eye + right_eye) / 2

        # calculate horizontal and vertical directions
        side = left_eye - right_eye
        up = eye_center - nose

        # prevent invalid rotations
        if np.linalg.norm(np.cross(up, side)) > 1e-6:
            # calculate head rotation relative to torso
            head = orient(
                data.joint("neck").qpos,
                torso,
                side,
                up
            )

            # calculate head positioning
            if np.isfinite(shoulders).all():
                # account for distance between face and skull center
                center = face_center + 0.115 * head[:, 1]
                # calculate position relative to shoulders
                target = torso.T @ (center - shoulders)
                # subtract default head height
                shift = target - np.array([0.0, 0.0, 0.16])
                # limit independent head displacement to 6cm
                length = np.linalg.norm(shift)
                if length > 0.06:
                    shift *= 0.06 / length

                # apply head movement
                data.joint("head_x").qpos[0] = shift[0]
                data.joint("head_y").qpos[0] = shift[1]
                data.joint("head_z").qpos[0] = shift[2]

    # calculate arm and leg movements
    for name, (a, b, c) in joint_mapping.items():

        start = person[a]
        middle = person[b]
        end = person[c]

        # only require first two keypoints for upper limb movement
        if not np.isfinite([start, middle]).all():
            continue

        # determine which body the limb belongs to
        if name.endswith("_arm"):
            parent = torso
        else:
            parent = pelvis

        upper = middle - start
        upper_length = np.linalg.norm(upper)
        if upper_length < 1e-6:
            continue
        upper /= upper_length

        quat = data.joint(f"{name}_base").qpos

        # maintain upper limb tracking if wrist or ankle is missing
        if not np.isfinite(end).all():
            rotation = np.empty(9)

            mujoco.mju_quat2Mat(rotation, quat)
            previous_axis = parent @ rotation.reshape(3, 3)[:, 0]

            orient(quat, parent, previous_axis, -upper)
            continue

        lower = end - middle

        lower_length = np.linalg.norm(lower)
        if lower_length < 1e-6:
            continue
        lower /= lower_length

        cross = np.cross(upper, lower)
        cross_length = np.linalg.norm(cross)

        # calculate elbow or knee angle
        angle = np.arctan2(
            cross_length,
            np.dot(upper, lower)
        )

        # calculate limb rotation relative to body
        if cross_length > 1e-6:
            orient(quat, parent, cross, -upper)
        else:
            mujoco.mju_quatZ2Vec(
                quat,
                parent.T @ (-upper)
            )

        data.joint(f"{name}_bend").qpos[0] = angle
    # update entire robot
    mujoco.mj_forward(model, data)

def get_person_info(CAMERA_PATH, FRAME_COUNT, TARGET_FRAME_RATIO,POSE_MODEL,DEPTH_MODEL,SEG_MODEL):
    
    #VIDEO CONFIG SETTINGS
    # Initialize VideoWriter
    CAMERA_PATH = cv2.VideoCapture(CAMERA_PATH)
    #get resolution    
    src_width = CAMERA_PATH.get(cv2.CAP_PROP_FRAME_WIDTH)
    src_height = CAMERA_PATH.get(cv2.CAP_PROP_FRAME_HEIGHT)
    
    #force scale each video...
    ##if width is bigger go on width else go on height for verticle
    if src_width >= src_height:
        scale = TARGET_FRAME_RATIO / src_width
    else:
        scale = TARGET_FRAME_RATIO / src_height
    width = int(src_width * scale)
    height = int(src_height * scale)

    count= 0
    while True:
        count+=1
        ##we only take in every nth skipped frame if not just move over it 
        if count % FRAME_COUNT != 0:
            success = CAMERA_PATH.grab()
            if not success:
                break
            continue
        success, frame = CAMERA_PATH.read()
        if not success:
            break
        #if we get a frame
        if success:
            #resize and call upon models
            frame = cv2.resize(frame,(width, height), interpolation=cv2.INTER_LINEAR)
            results_1 = POSE_MODEL(frame)
            result_frame = DEPTH_MODEL(frame, retina_masks=True)

            # layer models ontop of each other
            annotated_frame = results_1[0].plot()
            annotated_frame = result_frame[0].plot(img=annotated_frame)

            # extract pose and depth
            pose = results_1[0].keypoints.data.cpu().numpy()
            depth = result_frame[0].depth.data.cpu().numpy()


            # segment people
            seg = SEG_MODEL(frame, retina_masks=True, classes=[0])[0]

            # isolate person when only one is detected
            if len(pose) == 1 and seg.masks is not None and len(seg.masks.data) == 1:
                mask = seg.masks.data[0].cpu().numpy().astype(bool)
                # remove all background depth values
                depth = np.where(mask, depth, np.nan)
                
            height, width = depth.shape
            # approximate camera intrinsics
            fx = fy = width
            cx = width / 2
            cy = height / 2

            joints = np.full(pose.shape, np.nan, dtype=np.float32)

            # map depth to each keypoint
            for p, person in enumerate(pose):
                for i, (x, y, confidence) in enumerate(person):
                    if confidence < 0.5:
                        continue
                    if not (0 <= x < width and 0 <= y < height):
                        continue

                    u, v = int(x), int(y)
                    region = depth[max(0,v-2):v+3, max(0,u-2):u+3]
                    valid = region[np.isfinite(region) & (region > 0)]

                    if valid.size:
                        z = np.median(valid)

                        X = (x - cx) * z / fx
                        Y = (y - cy) * z / fy

                        joints[p, i] = [X, Y, z]

            # send movements to MuJoCo
            if not viewer.is_running():
                break
            with viewer.lock():
                update_robot(joints, pose)
            viewer.sync()

    CAMERA_PATH.release()
    viewer.close()
    cv2.destroyAllWindows()
def main():
    # Load the model
    model_pose = YOLO("yolo26n-pose.pt")
    model_depth = YOLO("yolo26n-depth.pt")
    model_seg = YOLO("yolo26n-seg.pt")
    #set function config        
    CAMERA_PATH = 0
    FRAME_COUNT = 1
    FRAME_RATIO = 480

    get_person_info(CAMERA_PATH, FRAME_COUNT, FRAME_RATIO, model_pose, model_depth,model_seg)

if __name__ == "__main__":
    main()

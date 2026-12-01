# SO-101 SmolVLA workflow

The VMware Ubuntu guest owns the cameras and the robot. It records MCAP and converts demonstrations locally. WSL is the CUDA training environment. The Mac can preview the cameras using Foxglove.

## Official dependencies

- ROS 2 Jazzy provides `rosbag2`, `rosbag2_py`, and the MCAP storage plugin. The VMware guest uses the installed ROS packages.
- [Hugging Face LeRobot v0.5.1](https://github.com/huggingface/lerobot/releases/tag/v0.5.1) provides LeRobotDataset v3 and SmolVLA. The VMware project virtual environment uses the same version. The official checkout in `third_party/lerobot` is pinned to `1396b9fab7aecddd10006c33c47a487ffdcb54b4`. Recreate it from a fresh project checkout with:

```bash
git clone --depth 1 --branch v0.5.1 https://github.com/huggingface/lerobot.git third_party/lerobot
```

## Record on Ubuntu

Start the project environment from the project root, using the VMware checkout:

```bash
cd /home/zmmm/SO101_Project
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
source install/setup.bash
```

Start the two-camera desktop preview and wait for all six teleoperation axes to follow. In the separate sourced terminal, run this once per demonstration.

```bash
python -m vla.collect record
```

The command checks for fresh messages on all six topics and assigns the next number under `data/raw/leader_pick_place_*`. Wait for all recorder subscriptions, demonstrate the task, then press Ctrl+C in the recording terminal. The command checks continuous alignment at 10 Hz and asks for a one-letter outcome. Press `s` for a clean success, `r` for success after a retry, or `f` for failure. It saves the outcome and check in `collection.json` next to the original bag. The check allows up to one second of total trimming during startup and shutdown and reports larger cuts for review.

When a batch is ready, assemble all the checked successful demonstrations into one new dataset.

```bash
python -m vla.collect build
```

The command prints the timestamped output path under `data/lerobot/`. For an explicit path, add `--output data/lerobot/screwdriver_pick_place_10hz`. To check and label an existing episode, run `python -m vla.collect check data/raw/leader_pick_place_004 --outcome success`. The default instruction is `Pick up the red-handled screwdriver and place it in the box.` If the object or task changes, place `--task "the new instruction"` before `record`, `check`, or `build`. Build selects the exact task text. Add `--include-retries` when the dataset should include successfully recovered attempts.

| ROS topic | Dataset field |
| --- | --- |
| `/so101/top/image_raw` | `observation.images.top` |
| `/so101/wrist/image_raw` | `observation.images.wrist` |
| `/so101/joint_states`, `/so101/gripper_position` | `observation.state` |
| `/so101/joint_targets`, `/so101/gripper_target` | `action` |

## Convert and inspect

```bash
python -m vla.convert_mcap data/raw/episode_0001 \
  --output data/lerobot/pick_place \
  --task "Pick up the block and put it in the box."
lerobot-dataset-viz --repo-id local/so101 --root data/lerobot/pick_place --episode-index 0
```

Specify multiple episode directories or MCAP files to build one dataset for the same task. The converter uses ROS bag receive timestamps for all six streams, preserves observation-before-action ordering, and samples at 20 Hz by default. It uses the project's joint ordering and calibration conversion to produce five joint values in calibrated degrees plus the calibrated gripper value for both state and action. It converts camera images to RGB and writes H.264 video using LeRobotDataset v3.

Review the camera roles and the alignment at gripper closure and object lift. This converter trims incomplete start and end frames and rejects a gap between valid frames. Pass `--fps` or `--max-skew-ms` to adjust the sampling cadence and observation age limit.

## Train on WSL

Prepare a separate WSL Python 3.12 environment at `~/SO101_Training/.venv`
with `torch==2.10.0+cu126`, `torchvision==0.25.0+cu126`,
`torchcodec==0.10.0`, and `lerobot[smolvla]==0.5.1`.
The training script selects PyAV for video decoding.

VMware retains the project and datasets. Set `VM` to the VMware SSH account
and reachable address, then mount its project read-only from WSL.
Install `sshfs` and `rsync` in WSL if needed.

```bash
VM="<VM_USER>@<VM_HOST>"
mkdir -p ~/mnt/SO101_Project
sshfs -o ro,reconnect,ServerAliveInterval=15 "${VM}:SO101_Project" ~/mnt/SO101_Project
```

Activate the WSL environment and keep caches and outputs on its local filesystem.

```bash
source ~/SO101_Training/.venv/bin/activate
export HF_HOME="$HOME/SO101_Training/.hf-home"
export HF_LEROBOT_HOME="$HOME/SO101_Training/.lerobot"
cd ~/mnt/SO101_Project
python -m vla.train_smolvla data/lerobot/pick_place \
  --output "$HOME/SO101_Training/outputs/pick_place_smoke" --steps 5 --batch-size 1
```

The trainer loads `lerobot/smolvla_base` and maps the top and wrist views to
`camera1` and `camera2`. Use a new output directory for each run. After a short
test, measure sustained training speed and GPU memory before choosing a full schedule.

Copy the complete run back to VMware, including the optimizer state and processors.

```bash
ssh "$VM" 'mkdir -p ~/SO101_Project/outputs'
rsync -a --info=progress2 "$HOME/SO101_Training/outputs/pick_place_smoke" "${VM}:SO101_Project/outputs/"
```

A five-step test with the official `lerobot/svla_so100_pickplace` dataset
passed on the 6 GB RTX 3060 Laptop GPU. The returned model's SHA-256 matched
the WSL copy. Custom demonstrations still require capture and validation.

## Verify the model-to-follower connection

To run inference on VMware, install the optional SmolVLA dependencies in the
project's Python environment:

```bash
python -m pip install 'lerobot[smolvla]==0.5.1'
```

Build and source the ROS overlay after changing the nodes.

```bash
colcon build --base-paths ros2 --packages-select so101_bringup --symlink-install
source install/setup.bash
ros2 run so101_bringup follower --ros-args -r __ns:=/so101 \
  -r __node:=policy_preview -p policy_mode:=preview
```

From a ROS-sourced Python environment with the SmolVLA dependencies, send one recorded
frame through the trained checkpoint. Use the checkpoint's `pretrained_model` directory.

```bash
python -m vla.infer_policy /path/to/pretrained_model \
  --dataset /path/to/converted_dataset --frame 0
```

The CLI predicts an action chunk and sends its first target to
`/so101/policy_preview`. The follower checks joint names, calibrated limits and
workspace, then replies on `/so101/policy_result`. Preview mode leaves the
serial port unopened. The payload uses the five LeRobot joint positions in
calibrated degrees and `gripper.pos` in the calibrated 0–100 range.

For a live single-target trial with the cameras already running, start one
follower on the serial port and keep the Xbox active.

```bash
ros2 launch so101_bringup so101.launch.py cameras:=false policy_mode:=live enable_motion:=true
```

Use the usual A return to reach NEUTRAL if needed. Hold RB with the sticks and
triggers released to apply a fresh target. B stops motion. The inference command
reads a new dual-camera and joint-state observation and sends the first
predicted step to `/so101/policy_action`.

```bash
python -m vla.infer_policy /path/to/pretrained_model --live \
  --task "Pick up the white object and put it in the box." --device cuda
```

Live inference must complete before the follower's observation timeout
(default 750 ms). Run the live CLI in an environment with the project hardware
dependencies and ROS 2 available. Use a checkpoint trained with this project's
joint units and camera mapping.

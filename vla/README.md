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

Start teleoperation with both cameras. It starts from any pose inside the calibrated range, including the folded pose. This command powers the arm.

```bash
./scripts/run_policy_capture.sh
```

Wait for all six teleoperation axes to follow. In a separate sourced terminal, run this once per demonstration.

```bash
python -m vla.collect record
```

The command checks for fresh messages on all six topics and assigns the next number under `data/raw/screwdriver_box_*`. Wait for all recorder subscriptions, demonstrate the task, then press Ctrl+C in the recording terminal. The command checks continuous alignment at 10 Hz and the calibrated joint range, then asks for a one-letter outcome. Press `s` for a clean success, `r` for success after a retry, or `f` for failure.

| Result | What happens |
| --- | --- |
| `s` | Converts the recording, appends it to `data/lerobot/screwdriver_box_10hz`, compares every new frame with the recording, then deletes the large MCAP |
| `r` | Keeps the MCAP. Run `python -m vla.collect add <folder>` to include it |
| `f` or `REVIEW` | Not added. Asks before deleting the MCAP and keeps it by default |

If conversion or comparison fails, the dataset stays as it was and the MCAP is kept. `meta/sources.json` in the dataset lists the recording behind each episode. The recording folder keeps its number, `metadata.yaml`, and `collection.json`. Add `--keep-raw` to keep the MCAP. After deletion, the frame rate and synchronization can no longer be changed for that recording.

The recording stays in memory (`/dev/shm`) until it is checked. Raw video is about 30 MB/s, and when Ubuntu flushes it to the virtual disk in one burst, VMware stalls every USB device for up to half a second. Conversion also runs in memory, and an MCAP that you keep is written to disk at a limited rate. Recording needs 2.5 GB of free memory and stops by itself when memory runs low. If the command is interrupted, the next `record` saves what was left in memory. `vla.record_episode` still writes directly to the given path, so avoid it for demonstrations.

The converter replaces a single corrupted camera frame with the clean frame before it and prints how many it repaired. The alignment check starts when all six topics have arrived, for at most five seconds. After that it allows one second of trimming in total and reports larger cuts for review.

| Dataset | Use |
| --- | --- |
| `data/lerobot/screwdriver_box_10hz` | Grows with every successful recording. Use it for the next training run |
| `data/lerobot/screwdriver_box_10hz_v1_frozen` | The six episodes that trained checkpoint 001000, formerly `leader_pick_place_10hz_20261201_133450`. Do not change it |

To assemble a separate dataset from recordings that still have their MCAP, run `python -m vla.collect build`. It prints the timestamped output path under `data/lerobot/`. To check and label an existing recording, run `python -m vla.collect check <folder> --outcome success`. The default instruction is `Pick up the red-handled screwdriver and place it in the box.` If the object or task changes, place `--task "the new instruction"` before the subcommand. Add `--include-retries` to `build` when the dataset should include successfully recovered attempts.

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

Demonstrations may use the whole calibrated range of each joint. The policy follower accepts the same range and clamps predictions that overshoot it by up to 5 degrees (`vla/limits.py`).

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
python -m vla.train_smolvla data/lerobot/screwdriver_box_10hz --probe
```

`--probe` times a few training steps at growing batch sizes and prints speed, GPU memory and hours per 10 passes over the data. Choose the batch size with the most frames per second.

Measured on the 6 GB RTX 3060 Laptop GPU on 2026-12-28, including about 1.1 GB used by Windows:

| Batch | Seconds per step | Frames per second | GPU memory |
|---|---|---|---|
| 1 | 0.19 | 5.3 | 3.1 GB |
| 4 | 0.24 | 17.0 | 3.4 GB |
| 8 | 0.39 | 20.4 | 4.2 GB |
| 12 | 0.54 | 22.1 | 4.9 GB |
| 16 | 0.72 | 22.1 | 5.7 GB |

A 150-step run at batch 8 held 2.5 steps/s, so 40,000 steps take about 4.5 hours. Then train:

```bash
python -m vla.train_smolvla data/lerobot/screwdriver_box_10hz \
  --output "$HOME/SO101_Training/outputs/screwdriver_50" \
  --batch-size 8 --steps 40000 --exclude 0 1 2 3 4 5
```

- The trainer copies the dataset to `<output>_dataset` first, so new recordings or a lost network mount do not affect the run.
- `--exclude 0 1 2 3 4 5` leaves out the six older demonstrations, which had other lighting and another box position.
- Every tenth remaining episode is held out. Record ten demonstrations per position in sequence, so that each position has one.
- Training images vary in brightness, contrast, saturation and sharpness. `--no-augment` turns this off.
- Ten checkpoints are kept, about 1.3 GB each. Change this with `--save-every`.
- Training uses bf16 on the GPU. Use `--precision no` if the loss becomes `nan`.
- Continue an interrupted run with `python -m vla.train_smolvla --resume --output <run>`.

Then compare the checkpoints on the held-out demonstrations:

```bash
python -m vla.compare_checkpoints "$HOME/SO101_Training/outputs/screwdriver_50" --exclude 0 1 2 3 4 5
```

It prints the mean joint error for each checkpoint and names the lowest. This ranks checkpoints and shows overfitting. It does not measure task success.

The trainer loads `lerobot/smolvla_base` and maps the top and wrist views to
`camera1` and `camera2`. Use a new output directory for each run.

Copy the complete run back to VMware, including the optimizer state and processors.

```bash
ssh "$VM" 'mkdir -p ~/SO101_Project/outputs'
rsync -a --info=progress2 "$HOME/SO101_Training/outputs/screwdriver_50" "${VM}:SO101_Project/outputs/"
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
workspace, then replies on `/so101/policy_result`. Preview mode accepts the full calibrated range and leaves the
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

### Five-prediction temporal ensemble (10 Hz datasets)

Run `python -m vla.remote_preview CHECKPOINT --rounds 31` on a GPU host
with SSH access to the VM and the updated project on both sides. This is
read-only. The VM aligns chunks using observation timestamps, interpolates
fractional steps and averages only their common time span. Warm-up is
excluded. The first four samples seed the history. With no overlap, the
history must refill. Compare raw and ensemble results on the same indices.
The first-target reports measure one target per eligible observation.
Overlap counts include multiple forecasts for the same future times.
Validation runs after capture. Neither count measures task success.

The local `infer_policy --live` route still sends at most one command and
defaults to one prediction. Opting into `--temporal-window 5` requires five overlapping predictions first. Its latest observation stamp
is preserved for the controller timeout. The 10 Hz trajectory frequency
must match training. Run `python -m unittest vla.test_temporal` for the
timestamp and window tests.

### Direct WSL preview on this rig

1. Keep the torque-off ROS camera and state preview running on VMware.
2. In WSL run `~/SO101_Training/run_direct_preview.sh`. It fetches the preview
   modules from the VM by SFTP, loads checkpoint 001000 and prints Ready.
3. Within 120 seconds run `cd ~/SO101_Project && ./scripts/run_direct_preview.sh`
   on VMware. The WSL process accepts one session from the VM Tailscale IP.
   Binary observations travel directly to WSL. No motion topic is published.
4. Inspect `outputs/direct_preview/*.json`. One warm-up is excluded, then
   120 observations are taken by default. The first four populate the window. Divide
   raw_targets_in_range or adjusted_targets_in_range by predicted_steps
   within each group. First compares one target per observation. Overlap
   includes all common future steps, so its denominator varies with speed.
   Observation age includes capture through ensemble return, excluding the
   offline pose checks. The latter are diagnostic and do not actuate the arm.

This setup uses VM 100.115.51.92 and WSL 100.110.37.110 on the same tailnet.
The WSL launcher also needs the VM SFTP address 192.168.146.135. A copy of
the launcher lives at scripts/wsl_direct_preview.sh for installation in WSL.


### Let the policy move the arm

Someone must be at the arm with the workspace clear. The arm moves by itself.

1. In WSL start the model server with enough predictions for the trial, for example
   `SO101_CHECKPOINT=outputs/screwdriver_50/checkpoints/020000/pretrained_model SO101_ROUNDS=400 ~/SO101_Training/run_direct_preview.sh`.
   Install the current launcher once with
   `cp ~/mnt/SO101_Project/scripts/wsl_direct_preview.sh ~/SO101_Training/run_direct_preview.sh`.
2. On VMware stop teleoperation, then run `./scripts/run_policy_trial.sh` for a check without torque.
3. Restart the model server and run `./scripts/run_policy_trial.sh --execute --speed 12`.

| Setting | Value |
| --- | --- |
| `--speed` | Joint speed limit, 20 deg/s by default and 60 at most. Demonstrations move at about 30 deg/s |
| `--seconds` | Longest trial, 90 by default |
| Blocked arm | Stops when a joint stays more than 15 degrees from its target. The elbow alone sags up to 5 degrees |
| Old data | Stops when the plan is older than 750 ms or a camera image older than 250 ms |

Every stop keeps torque on and holds the last target. Ctrl+C also holds first. Support the arm, then press Ctrl+C again to release it. If the model connection fails before the arm is powered, the script exits by itself.

### Asynchronous action queue

The direct preview launcher now runs a 10 Hz read-only queue on VMware
while WSL predicts the next 50-step chunk. Each five-way ensemble replaces
the pending plan. Queue lookups interpolate at the actual observation age.
The timer uses monotonic deadlines, while the camera stamps and age check
require ROS system time. The latest observation must be at most 750 ms old
both before and after validation. An expired, invalid, late or missing
target has no preview output. This does not publish any motor commands.

The raw and ensemble comparisons are restricted to the first 31 inferences
for comparison with the previous experiment. The queue runs for the full
session after the initial four predictions. Use all_ages_ms for full-run
latency. Queue rows contain separate tick and end timestamps in nanoseconds,
and preview_target only for accepted samples. Check the status counts,
intervals and target ages with the project Python interpreter:

```bash
.venv/bin/python scripts/queue_summary.py outputs/direct_preview/<report>.json
```

For a different test duration set SO101_ROUNDS in WSL (5 through 300).
The preview test samples measured state without moving the robot. This
does not test servo tracking or task success.

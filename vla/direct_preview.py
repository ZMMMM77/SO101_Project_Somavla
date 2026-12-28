"""Direct, read-only SO101 preview over the two project Tailscale addresses."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import socket
import struct
import time

import numpy as np

from .remote_preview import DEFAULT_TASK, CAMERAS, OBSERVATION_KEYS, comparison
from .infer_policy import live_frame, load_policy, predict_actions
from .temporal import TemporalEnsemble

VM = "100.115.51.92"
GPU = "100.110.37.110"
PORT = 48171
MAX_ROUNDS = 1000


def send(sock, data):
    sock.sendall(struct.pack("!I", len(data)))
    sock.sendall(data)


def receive(sock):
    def read(n):
        data = bytearray(n)
        view = memoryview(data)
        while view:
            count = sock.recv_into(view)
            if not count:
                raise EOFError("Direct peer disconnected")
            view = view[count:]
        return data
    size, = struct.unpack("!I", read(4))
    if not 0 < size <= 8_000_000:
        raise ValueError("Invalid message length")
    return read(size)


def encode(frame):
    values = {}
    for k in OBSERVATION_KEYS:
        x = frame[k].detach().cpu().numpy()
        values[k] = np.rint(x*255).astype(np.uint8) if k in CAMERAS.values() else x
    with BytesIO() as out:
        np.savez(out, **values)
        return out.getvalue()


def decode(data):
    import torch
    with np.load(BytesIO(data), allow_pickle=False) as arrays:
        frame = {k: torch.from_numpy(arrays[k]) for k in OBSERVATION_KEYS}
    for key in CAMERAS.values():
        frame[key] = frame[key].float()/255
    frame.update(task=DEFAULT_TASK, robot_type="so101_follower")
    return frame


def setup(sock):
    sock.settimeout(90)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def gpu(checkpoint, rounds, bf16=False):
    import torch
    if bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 requires CUDA support")
    torch.set_num_threads(2)
    model, pre, post = load_policy(checkpoint.resolve(), "cuda")
    torch.manual_seed(42)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((GPU, PORT))
        listener.listen(1)
        listener.settimeout(120)
        print("Ready", listener.getsockname(), next(model.parameters()).device, flush=True)
        deadline = time.monotonic()+120
        while True:
            listener.settimeout(max(0.1, deadline-time.monotonic()))
            conn, peer = listener.accept()
            if peer[0] == VM:
                break
            conn.close()
            if time.monotonic() >= deadline:
                raise TimeoutError
    with conn:
        setup(conn)
        print("Direct peer", peer, flush=True)
        send(conn, str(rounds).encode())
        for i in range(rounds+1):
            try:
                frame = decode(receive(conn))
            except (EOFError, ConnectionResetError):
                print("The virtual machine ended the session after", i, "predictions", flush=True)
                break
            start = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                p = predict_actions(model, pre, post, frame)
            ms = (time.perf_counter()-start)*1000
            send(conn, json.dumps([ms,p.tolist()]).encode())
            if i%5 == 0:
                print(i, round(ms,1), flush=True)


def observe(output, queued=True, policy_session=None):
    from .action_queue import PreviewQueue
    import rclpy
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node("so101_direct_preview")
    records, timings, wire = [], [], []
    history = TemporalEnsemble()
    from .infer_policy import POSITION_KEYS
    from std_msgs.msg import String
    replies = []
    def receive_result(message):
        result = json.loads(message.data)
        if ((policy_session and result.get("session") == policy_session)
                or (not policy_session and result.get("mode") == "preview")):
            replies.append(result)

    goal_topic = "/so101/policy_queue" if policy_session else "/so101_eval/policy_preview"
    result_topic = "/so101/policy_queue_result" if policy_session else "/so101_eval/policy_result"
    pub = node.create_publisher(String, goal_topic, 10)
    sub = node.create_subscription(String, result_topic, receive_result, 50)

    def deliver(row):
        packet = dict(stamp_ns=row["stamp"], positions=dict(zip(POSITION_KEYS, row["preview_target"], strict=True)))
        if policy_session:
            packet.update(session=policy_session, sequence=row["due"])
        pub.publish(String(data=json.dumps(packet)))
    queue = PreviewQueue(on_preview=deliver) if queued else None
    try:
        with socket.create_connection((GPU, PORT), 8, source_address=(VM, 0)) as conn:
            setup(conn)
            peer = conn.getpeername()
            print("Direct", conn.getsockname(), peer, flush=True)
            if policy_session:
                deadline = time.monotonic()+3
                while not pub.get_subscription_count() and time.monotonic()<deadline:
                    rclpy.spin_once(node, timeout_sec=.05)
                if not pub.get_subscription_count():
                    raise RuntimeError("Policy queue has no follower subscriber")
            rounds = int(receive(conn))
            if not 5 <= rounds <= MAX_ROUNDS:
                raise ValueError("Unexpected observation count")
            for i in range(rounds+1):
                ended = next((reply for reply in replies if reply.get("finished")), None)
                if ended:
                    print("The follower ended the trial:", ended["reason"], flush=True)
                    break
                frame, stamp = live_frame(node, DEFAULT_TASK)
                start = time.perf_counter()
                send(conn, encode(frame))
                ms, values = json.loads(receive(conn))
                elapsed = (time.perf_counter()-start)*1000
                actions = np.asarray(values,dtype=float)
                if actions.shape != (50,6) or not np.isfinite(actions).all():
                    raise ValueError("Invalid model output")
                if not i:
                    continue
                state = frame["observation.state"].cpu().numpy().reshape(-1)
                avg = history.update(stamp, actions)
                age = (node.get_clock().now().nanoseconds-stamp)/1e6
                records.append((stamp,age,state,actions,avg,history.ready))
                if queue is not None:
                    queue.replace(stamp, avg if history.ready else None)
                timings.append(ms)
                wire.append(elapsed-ms)
                if i%5 == 0:
                    print(i, "age ms", round(age,1), flush=True)
    finally:
        if queue is not None:
            queue.stop()
        if pub.get_subscription_count():
            until = time.monotonic()+0.3
            while time.monotonic()<until:
                rclpy.spin_once(node,timeout_sec=0.02)
        node.destroy_node()
        rclpy.shutdown()
    # Limit the expensive post-run comparison to the same initial 31 as before.
    report = comparison(records[:31])
    report["comparison_rounds"] = len(records[:31])
    report.update(rounds=len(records), all_ages_ms=[r[1] for r in records],
                  all_stamps_ns=[int(r[0]) for r in records],
                  state_spread=np.ptp([r[2] for r in records],axis=0).tolist())
    if queue is not None:
        report["queue"] = queue.report()
    report["policy_queue_replies" if policy_session else "preview_replies"] = replies
    report.update(gpu_ms=timings, transport_and_codec_ms=wire, peer=peer)
    with output.open("x") as f:
        json.dump(report, f, allow_nan=False)
    print("Saved", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gpu", type=Path)
    group.add_argument("--observe", type=Path)
    parser.add_argument("--rounds", type=int, default=31)
    parser.add_argument("--no-queue", action="store_true", help="Disable 10 Hz preview on the VM")
    parser.add_argument("--bf16", action="store_true", help="WSL: use CUDA bfloat16 autocast")
    parser.add_argument("--policy-session", help="Route validated queue output to a SO-101 policy follower")
    args = parser.parse_args()
    if args.policy_session and (args.gpu or args.no_queue):
        parser.error("--policy-session needs --observe and an enabled queue")
    if not 5 <= args.rounds <= MAX_ROUNDS:
        parser.error(f"Choose 5 to {MAX_ROUNDS} predictions")
    if args.gpu:
        gpu(args.gpu, args.rounds, args.bf16)
    else:
        observe(args.observe, not args.no_queue, args.policy_session)

